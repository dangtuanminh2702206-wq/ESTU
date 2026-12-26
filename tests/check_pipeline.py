"""Kiểm chứng executable qua CLI và regression cho các lỗi được sửa."""
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

from reference import compare_checkpoint

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT/'build'/('estu_sim.exe' if os.name == 'nt' else 'estu_sim')
RESULTS = ROOT/'build/pipeline'
DATA = ROOT/'data'
GOLDEN = ROOT/'tests/data/golden_official.csv'


def run(*args, status=0):
    # GCC/MinGW và CRT char-path có thể không nhận đường dẫn tuyệt đối chứa dấu.
    # cwd đã là ROOT: truyền các fixture/output nội bộ bằng đường dẫn tương đối.
    normalized = [str(arg.relative_to(ROOT)) if isinstance(arg, Path) else str(arg) for arg in args]
    command = [str(BIN), '--stats-dir', str(RESULTS.relative_to(ROOT)), *normalized]
    process = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    if process.returncode != status:
        raise AssertionError(f'{args}: exit {process.returncode}, expected {status}\n{process.stderr}')
    return process


def check_input_protection(temp):
    """Chỉ dùng bản sao để một phiên bản lỗi cũng không thể phá fixture gốc."""
    data = temp/'data'
    shutil.copytree(DATA, data, dirs_exist_ok=True)
    raw = temp/'readable_txt/raw_input.txt'
    raw.parent.mkdir(exist_ok=True)
    shutil.copyfile(ROOT/'readable_txt/raw_input.txt', raw)
    custom = temp/'custom_signal.txt'
    shutil.copyfile(raw, custom)
    cases = [(file, ['--input', 'binary', '--output', file]) for file in data.glob('*.bin')]
    cases += [
        (raw, ['--input', 'auto', '--checkpoints', raw]),
        (custom, ['--raw', custom, '--output', custom]),
        (raw, ['--raw', raw, '--trace', raw]),
        (raw, ['--input', 'binary', '--output', raw]),
        (data/'weights_Q.bin', ['--input', 'binary', '--trace', data/'../data/weights_Q.bin']),
    ]
    # Tên khác, cùng tệp vật lý. Một số hệ thống tệp không hỗ trợ hard link.
    alias = temp/'alias.csv'
    try:
        if not alias.exists():
            alias.hardlink_to(data/'weights_Q.bin')
    except OSError:
        pass
    else:
        cases.append((data/'weights_Q.bin', ['--output', alias]))
    for target, arguments in cases:
        before = target.read_bytes()
        failed = run(data, 1, *arguments, status=2)
        assert 'Refusing to overwrite input' in failed.stderr, failed.stderr
        assert target.read_bytes() == before, target
    return len(cases)


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    logs = []
    final = {}
    with GOLDEN.open(newline='') as file:
        for r in csv.DictReader(file):
            if r['op'] == '25':
                final.setdefault(int(r['t']), []).append(r['value'])
    output = RESULTS/'output.csv'
    checkpoints = RESULTS/'checkpoints.csv'
    for count in (1, 2, 10, 200):
        args = ['data', count, '--input', 'binary', '--output', output]
        if count == 200:
            args += ['--checkpoints', checkpoints]
        else:
            args += ['--no-trace']
        result = run(*args)
        with output.open(newline='') as file:
            rows = list(csv.reader(file))
        assert rows == [['t', *[f'class{i}' for i in range(13)]],
                        *[[str(t), *final[t]] for t in range(count)]]
        logs.append(f'PASS T={count}: {count*13} official classifier bits matched.')
        if count == 200:
            (RESULTS/'run_log.txt').write_text(result.stdout, encoding='utf-8')
    counts, mismatches, first = compare_checkpoint(checkpoints, DATA, GOLDEN)
    assert counts == {'output': 249400, 'potential': 130600} and mismatches == 0, first
    logs.append('PASS all ops: 249400 upstream outputs + 130600 independent Python potentials.')
    temp = ROOT/'build/integration_scratch'
    temp.mkdir(exist_ok=True)
    cases = check_input_protection(temp)
    logs.append(f'PASS {cases} input/output collision cases without modifying the inputs.')
    raw_output, raw_checkpoints = temp/'raw.csv', temp/'raw_checkpoints.csv'
    run('data', 200, '--input', 'raw', '--output', raw_output, '--checkpoints', raw_checkpoints,
        '--stats-dir', temp, '--no-trace')
    assert raw_output.read_bytes() == output.read_bytes()
    assert raw_checkpoints.read_bytes() == checkpoints.read_bytes()
    logs.append('PASS raw input mode: all op outputs and potentials match binary input mode.')

    # A short row must never borrow from the next one, even if enough tokens exist.
    row = ' '.join(['0'] * 16)
    probe = temp/'row_shape.txt'
    for invalid in ['0 ' * 15, '0 ' * 17, '', '1 ' * 15 + 'inf', '0 ' * 15 + '\x00']:
        probe.write_bytes(f'{row}\r\n{invalid}\r\n{row}\r\n'.encode())
        bad = run('data', 2, '--raw', probe, '--stats-dir', temp, '--no-trace', status=2)
        assert 'line 2' in bad.stderr, bad.stderr
    probe.write_bytes((row.replace(' ', '\t') + '\r\n' + row).encode())
    run('data', 2, '--raw', probe, '--stats-dir', temp, '--no-trace')
    logs.append('PASS raw row width, invalid tokens, CRLF, tabs and final line without newline.')

    for folder, preferred in [('with_raw', True), ('without_raw', False)]:
        fresh = temp/folder/'data'
        shutil.copytree(DATA, fresh, dirs_exist_ok=True)
        if preferred:
            raw = fresh.parent/'readable_txt/raw_input.txt'
            raw.parent.mkdir(exist_ok=True)
            raw.write_text(row)
        selected = 'raw' if preferred else 'binary'
        chosen = run(fresh, 1, '--input', 'auto', '--stats-dir', temp, '--no-trace')
        assert f'Input auto -> {selected}' in chosen.stdout
        assert ('Binary ignored' in chosen.stdout) == preferred
    logs.append('PASS auto reports the selected source and explains the binary fallback.')

    short_raw = temp/'short_raw.txt'
    short_raw.write_text('1 2 3\n')
    rejected = run('data', 200, '--raw', short_raw, status=2)
    assert 'Raw input missing' in rejected.stderr
    long_raw = temp/'long_raw.txt'
    long_raw.write_text('0'*128 + ' 0'*15)
    rejected = run('data', 1, '--raw', long_raw, status=2)
    assert 'token too long' in rejected.stderr
    bad_data = temp/'bad_data'
    shutil.copytree(DATA, bad_data, dirs_exist_ok=True)
    for name, content in [('input_spikes.bin', b'\x02'+(DATA/'input_spikes.bin').read_bytes()[1:]),
                          ('input_spikes.bin', b'\x00'),
                          ('input_spikes.bin', (DATA/'input_spikes.bin').read_bytes()+b'\x00'),
                          ('weights_Q.bin', b'\x00')]:
        (bad_data/name).write_bytes(content)
        run(bad_data, 200, '--input', 'binary', status=2)
        shutil.copy2(DATA/name, bad_data/name)
    scales = bytearray((DATA/'layer_scales.bin').read_bytes())
    scales[:4] = b'\x00\x00\xc0\x7f'
    (bad_data/'layer_scales.bin').write_bytes(scales)
    run(bad_data, 1, '--input', 'binary', status=2)
    logs.append('PASS invalid raw, binary length, non-binary spike and NaN layer scale rejected.')
    wrong = temp/'wrong.csv'
    changed = False
    with checkpoints.open(newline='') as source, wrong.open('w', newline='') as dest:
        reader, writer = csv.reader(source), csv.writer(dest)
        writer.writerow(next(reader))
        for row in reader:
            if row[:5] == ['3','12','potential','0','2']:
                row[-1] = str(int(row[-1])+1)
                changed = True
            writer.writerow(row)
    assert changed
    _, errors, first_error = compare_checkpoint(wrong, DATA, GOLDEN)
    assert errors == 1 and first_error['expected'] == '-2528' and first_error['actual'] == '-2527'
    logs.append(f'PASS injected mismatch detected: {first_error}')
    for args in [('data','201'), ('data','junk'), ('data','2abc'),
                 ('data','1','--input','unknown'), ('data','1','--scale','nan'),
                 ('data','1','--stats-dir',''), ('data','1','--output','--no-trace')]:
        run(*args, status=2)
    logs.append('PASS invalid CLI arguments rejected.')
    report = {
        'official_commit': '68f4a04b1548ec64d318ba5e21f85bb7bec03d2a',
        'timesteps': 200, 'official_op_output_values': counts['output'],
        'independent_python_potentials': counts['potential'], 'mismatches': mismatches,
        'raw_and_binary_modes_equal': True,
        'golden_sha256': hashlib.sha256(GOLDEN.read_bytes()).hexdigest(),
        'scope': 'one published input/weights/configuration window',
    }
    (RESULTS/'verification_summary.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    (RESULTS/'integration_tests.txt').write_text('\n'.join(logs)+'\n', encoding='utf-8')
    print('\n'.join(logs), flush=True)


if __name__ == '__main__':
    main()
