"""Build ESTU C11. --test chạy unit test và đối chiếu golden độc lập."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

from scripts.studies import STUDIES

ROOT = Path(__file__).resolve().parent


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test', action='store_true')
    parser.add_argument('--debug', action='store_true')
    parser.add_argument('--experiments', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--quick', action='store_true', help='DSE smoke suite thay cho --full.')
    mode.add_argument('--study', choices=STUDIES, help='Chạy nhóm khảo sát T=200, dùng controlled để so sánh A–D.')
    parser.add_argument('--jobs', type=int, help='Số cấu hình DSE chạy song song.')
    parser.add_argument('--results-dir', help='Thư mục DSE mới, giữ các lần chạy trước.')
    parser.add_argument('--sanitize', action='store_true',
                        help='Bắt lỗi signed overflow và shift bằng trap của GCC.')
    args = parser.parse_args()
    if args.study:
        args.experiments = True
    if (args.test or args.experiments) and not __debug__:
        parser.error('Verification requires assertions. Disable -O and PYTHONOPTIMIZE.')
    if args.jobs is not None and (args.jobs < 1 or not args.experiments):
        parser.error('--jobs needs --experiments and a positive number')
    if (args.quick or args.results_dir) and not args.experiments:
        parser.error('--quick and --results-dir require --experiments')
    compiler = shutil.which('gcc')
    if not compiler:
        parser.error('GCC not found. Add the GCC bin directory to PATH.')
    (ROOT/'build').mkdir(exist_ok=True)
    (ROOT/'results').mkdir(exist_ok=True)
    suffix = '.exe' if os.name == 'nt' else ''
    flags = ['-std=c11', '-Wall', '-Wextra', '-Wpedantic', '-Werror']
    flags += ['-O0', '-g3'] if args.debug else ['-O2']
    if args.sanitize:
        flags += ['-fsanitize=shift,signed-integer-overflow', '-fsanitize-undefined-trap-on-error']
    core = [str(p.relative_to(ROOT)) for p in sorted((ROOT/'src').glob('*.c'))
            if p.name not in ('main.c', 'cli.c')]
    main_bin = ROOT/'build'/('estu_sim'+suffix)
    subprocess.run([compiler, *flags, 'src/main.c', 'src/cli.c', *core,
                    '-o', str(main_bin.relative_to(ROOT)), '-lm'], cwd=ROOT, check=True)
    print('Build PASS: build/'+main_bin.name, flush=True)
    if args.test:
        logs = []
        for entry in sorted((ROOT/'tests').glob('test_*.c')):
            unit = ROOT/'build'/(entry.stem+suffix)
            subprocess.run([compiler, *flags, str(entry.relative_to(ROOT)), *core,
                            '-o', str(unit.relative_to(ROOT)), '-lm'], cwd=ROOT, check=True)
            test = subprocess.run([str(unit)], cwd=ROOT, text=True, capture_output=True, check=True)
            logs.append(test.stdout+test.stderr)
            print(test.stdout, end='', flush=True)
        (ROOT/'build/unit_tests.txt').write_text(''.join(logs), encoding='utf-8')
        subprocess.run([sys.executable, 'tests/check_pipeline.py'], cwd=ROOT, check=True)
        subprocess.run([sys.executable, 'tests/check_execution.py'], cwd=ROOT, check=True)
        subprocess.run([sys.executable, 'tests/check_dse.py'], cwd=ROOT, check=True)
        subprocess.run([sys.executable, 'tests/check_studies.py'], cwd=ROOT, check=True)
        subprocess.run([sys.executable, 'tests/check_failure_reporting.py'], cwd=ROOT, check=True)
    if args.experiments:
        selection = ['--quick'] if args.quick else ['--full']
        default_dir = 'results/dse_quick' if args.quick else 'results/dse'
        if args.study:
            selection = ['--study', args.study]
            default_dir = f'results/study_{args.study}'
        directory = args.results_dir or default_dir
        subprocess.run([sys.executable, 'scripts/run_experiments.py', *selection,
                        '--output', directory, '--jobs', str(args.jobs or 1)], cwd=ROOT, check=True)
    # Giữ tên executable tại gốc cho thao tác chạy cũ.
    shutil.copy2(main_bin, ROOT/main_bin.name)


if __name__ == '__main__':
    main()
