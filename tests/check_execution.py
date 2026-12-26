"""Regression cho profiling/cache; kiểm tra số đo độc lập với C."""
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess

from execution_checks import verify_reports

ROOT=Path(__file__).resolve().parents[1]
BIN=ROOT/'build'/('estu_sim.exe' if os.name=='nt' else 'estu_sim')


def run(directory, *args, status=0):
    p=subprocess.run([str(BIN),'data','2','--input','binary','--stats-dir',str(directory),*args],
                     cwd=ROOT,text=True,capture_output=True)
    assert p.returncode==status,(args,p.returncode,p.stderr)


def main():
    verify_reports(ROOT/'build/pipeline')
    baseline=Path('build/execution_with_observer')
    plain=Path('build/execution_without_observer')
    run(baseline,'--checkpoints',str(baseline/'checkpoints.csv'))
    run(plain,'--no-trace')
    traced=verify_reports(ROOT/baseline)
    silent=verify_reports(ROOT/plain,trace=False)
    for key in traced.keys()-{'trace_rows','pe_trace_rows','dataflow_trace_rows',
                              'cpu_seconds_with_trace_and_checkpoints'}:
        assert traced[key]==silent[key],key
    edge=Path('build/execution_tail_tiles')
    run(edge,'--tile-m','7','--tile-k','19','--history-tile','23','--buffer-kb','1')
    verify_reports(ROOT/edge)
    for option,value in [('--tile-m','0'),('--tile-m','33'),('--tile-k','129'),
                         ('--history-tile','201'),('--buffer-kb','0'),('--buffer-kb','65')]:
        run(plain,option,value,status=2)

    # Các bảng số đo bị sửa đồng bộ nên vẫn nhất quán với nhau;
    # oracle replay phải tự phát hiện chúng khác traffic của trace.
    negative=ROOT/'build/execution_corrupt_metrics'
    shutil.copytree(ROOT/baseline,negative,dirs_exist_ok=True)
    summary=json.loads((negative/'summary.json').read_text())
    summary['dram_read_bytes']+=64
    summary['dram_read_MB']=summary['dram_read_bytes']/1e6
    (negative/'summary.json').write_text(json.dumps(summary),encoding='utf-8')
    for name,key,row_key in [('op_stats.csv','dram_read_bytes','op'),
                              ('dram_traffic.csv','dram_read_bytes','tensor')]:
        with (negative/name).open(newline='') as file:
            reader=csv.DictReader(file); header=reader.fieldnames; rows=list(reader)
        selected=next(r for r in rows if r[row_key]==('0' if row_key=='op' else 'W_emb_proj'))
        selected[key]=str(int(selected[key])+64)
        with (negative/name).open('w',newline='') as file:
            writer=csv.DictWriter(file,header); writer.writeheader(); writer.writerows(rows)
    try:
        verify_reports(negative)
    except AssertionError as error:
        assert error.args and error.args[0][0]=='independent cache replay',str(error)
    else:
        raise AssertionError('Oracle accepted corrupted DRAM metrics.')
    logs=[
        'PASS per-function/per-element/per-block counters from independent ESTU dimensions.',
        'PASS every load/compute/write shape, dtype, range, bytes and trace count.',
        'PASS independent Python LRU replay matches every op DRAM byte/fill/writeback count.',
        'PASS checkpoints and trace do not perturb modeled cache/DRAM metrics.',
        'PASS tail tiles M7/K19/H23 and invalid configuration rejection.',
        'PASS independently replayed trace rejects internally consistent +64-byte report corruption.',
    ]
    (ROOT/'build/execution_verification.txt').write_text('\n'.join(logs)+'\n',encoding='utf-8')
    print('\n'.join(logs),flush=True)


if __name__=='__main__': main()
