"""Integration DSE: golden, replay cache/local/PE, observer và negative tests.

python tests/check_dse.py --quick
python tests/check_dse.py --full  # mọi cấu hình dưới đây chạy 200 timestep
"""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess

from dse_checks import verify_dse_reports, verify_pe_trace, verify_dataflow_trace

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT/'build'/('estu_sim.exe' if os.name == 'nt' else 'estu_sim')


def run(directory, timesteps, options=(), status=0, observer=True):
    relative = directory.relative_to(ROOT)
    command = [str(BIN),'data',str(timesteps),'--input','binary',
               '--stats-dir',str(relative),*options]
    if observer:
        command += ['--checkpoints',str(relative/'checkpoints.csv')]
    else:
        command += ['--no-trace']
    process = subprocess.run(command,cwd=ROOT,text=True,capture_output=True)
    assert process.returncode == status, (command,process.returncode,status,process.stderr)
    if status == 0:
        (directory/'run_log.txt').write_text(process.stdout+process.stderr,encoding='utf-8')


def tamper_csv(path, field, change):
    with path.open(newline='',encoding='utf-8') as file:
        reader = csv.DictReader(file)
        header, rows = reader.fieldnames,list(reader)
    rows[0][field] = change(rows[0][field])
    with path.open('w',newline='',encoding='utf-8') as file:
        writer = csv.DictWriter(file,header)
        writer.writeheader(); writer.writerows(rows)


def must_reject(callback, label):
    try:
        callback()
    except AssertionError:
        return
    raise AssertionError(f'Independent checker accepted {label}')


def check_path_collisions(output):
    """Các file log/output không được cùng trỏ một file và làm mất nội dung cũ."""
    cases = [
        ('output_pe','pe_trace.csv',lambda d:['--output',f'{d}/pe_trace.csv']),
        ('checkpoint_local','dataflow_trace.csv',lambda d:['--checkpoints',f'{d}/dataflow_trace.csv']),
        ('output_summary','summary.json',lambda d:['--output',f'{d}/summary.json']),
        ('checkpoint_report','op_stats.csv',lambda d:['--checkpoints',f'{d}/op_stats.csv']),
        ('trace_report','summary.txt',lambda d:['--trace',f'{d}/summary.txt']),
        ('alias_output_checkpoint','output.csv',lambda d:['--checkpoints',f'{d}/./output.csv']),
        ('alias_pe','pe_trace.csv',lambda d:['--output',f'{d}/../{Path(d).name}/pe_trace.csv']),
        ('alias_trace_output','output.csv',lambda d:['--trace',f'{d}/./output.csv']),
    ]
    if os.name == 'nt':
        cases += [
            ('case_pe','pe_trace.csv',lambda d:['--output',f'{d}/PE_TRACE.CSV']),
            ('slash_local','dataflow_trace.csv',lambda d:['--checkpoints',(f'{d}/dataflow_trace.csv').replace('/','\\')]),
        ]
    for name,filename,arguments in cases:
        directory = output/'path_collisions'/name
        directory.mkdir(parents=True,exist_ok=True)
        target = directory/filename
        original = b'KEEP_EXISTING_ARTIFACT\n'
        target.write_bytes(original)
        relative = str(directory.relative_to(ROOT)).replace('\\','/')
        command = [str(BIN),'data','1','--input','binary','--stats-dir',relative,*arguments(relative)]
        process = subprocess.run(command,cwd=ROOT,text=True,capture_output=True)
        assert process.returncode == 2, ('path collision accepted',name,process.returncode)
        assert target.read_bytes() == original, ('path collision truncated existing file',name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--quick',action='store_true')
    mode.add_argument('--full',action='store_true')
    args = parser.parse_args()
    T = 200 if args.full else 10
    output = ROOT/'build/dse_checks'
    output.mkdir(parents=True,exist_ok=True)
    manifest = {'status':'RUNNING','timesteps':T,'configurations':[]}
    manifest_path = ROOT/'build/dse_test_verification.json'
    manifest_path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    configs = [
        ('baseline', ['--dataflow','baseline']),
        ('os', ['--dataflow','os','--history-tile','3','--pe-rows','4','--pe-cols','4']),
        ('is', ['--dataflow','is','--history-tile','3','--pe-rows','4','--pe-cols','4']),
        ('is_spill', ['--dataflow','is','--tile-m','16','--tile-k','32','--history-tile','3',
                      '--local-buffer-kb','1','--pe-rows','2','--pe-cols','2','--mac-lanes','2']),
        ('ws_small', ['--dataflow','ws','--history-tile','3','--local-buffer-kb','4']),
        ('ws_resident', ['--dataflow','ws','--history-tile','3','--local-buffer-kb','64',
                         '--pe-rows','8','--pe-cols','8','--mac-lanes','2','--and-lanes','2']),
        ('tail', ['--dataflow','is','--tile-m','7','--tile-k','19','--history-tile','3',
                  '--pe-rows','16','--pe-cols','16','--mac-lanes','4','--and-lanes','4']),
    ]
    summaries = {}
    for name,options in configs:
        directory = output/name
        run(directory,T,options)
        summary = verify_dse_reports(directory, check_baseline=(name == 'baseline' and T == 200))
        summaries[name] = summary
        manifest['configurations'].append({'config':name,'status':'PASS','timesteps':T,
                                           'mismatches':0,'cache_replay':'PASS',
                                           'local_replay':'PASS','pe_replay':'PASS'})
        manifest_path.write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
        print(f'PASS DSE {name}: full golden prefix, cache/local/PE independent replay.',flush=True)
    baseline = summaries['baseline']
    for name,summary in summaries.items():
        for key in ('kernel_mul','kernel_add','kernel_and','logical_popcount16',
                    'skipped_zero','total_mul','total_add'):
            assert summary[key] == baseline[key], ('useful arithmetic invariant',name,key)
    assert summaries['is_spill']['partial_sum_spill_count'] > 0
    assert summaries['is_spill']['partial_sum_spill_count'] == summaries['is_spill']['partial_sum_reload_count']
    assert summaries['ws_resident']['weight_reuse_count'] > 0

    # Observer thay đổi file log, không thay đổi arithmetic/schedule/cache/counter.
    plain = output/'is_spill_without_observer'
    run(plain,T,configs[3][1],observer=False)
    silent = json.loads((plain/'summary.json').read_text())
    traced = summaries['is_spill']
    excluded = {'trace_rows','pe_trace_rows','dataflow_trace_rows',
                'cpu_seconds_with_trace_and_checkpoints'}
    for key in traced.keys()-excluded:
        assert traced[key] == silent[key], ('observer changes model state',key)
    assert (plain/'output.csv').read_bytes() == (output/'is_spill/output.csv').read_bytes()

    # Negative tests: giữ output/counter cũ, cố ý làm hỏng trace phải bị phát hiện.
    negative = output/'corrupt_pe'
    shutil.copytree(output/'tail',negative,dirs_exist_ok=True)
    tamper_csv(negative/'pe_trace.csv','idle_slots',lambda value:str(int(value)+1))
    must_reject(lambda:verify_pe_trace(negative,summaries['tail']),'PE slot corruption')
    negative_local = output/'corrupt_local'
    shutil.copytree(output/'ws_resident',negative_local,dirs_exist_ok=True)
    tamper_csv(negative_local/'dataflow_trace.csv','resident_bytes',lambda value:str(int(value)+1))
    must_reject(lambda:verify_dataflow_trace(negative_local,summaries['ws_resident']),
                'local LRU/residency corruption')

    invalid = [('--dataflow','invalid'),('--pe-rows','0'),('--pe-rows','17'),
               ('--pe-cols','0'),('--mac-lanes','3'),('--and-lanes','0'),
               ('--local-buffer-kb','0'),('--local-buffer-kb','65')]
    for options in invalid:
        run(output/'invalid',1,options,status=2,observer=False)
    run(output/'invalid',1,['--tile-m','32','--tile-k','128','--local-buffer-kb','1'],
        status=2,observer=False)
    check_path_collisions(output)
    manifest.update(status='PASS',observer_isolation='PASS',negative_pe_trace='PASS',
                    negative_local_trace='PASS',invalid_configurations='PASS',
                    output_path_collisions='PASS',mismatches=0)
    manifest_path.write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print('PASS DSE observer isolation, arithmetic invariants, invalid configurations and negative traces.',flush=True)


if __name__ == '__main__':
    main()
