"""Kiểm tra việc báo sai lệch với dữ liệu giả lập, không thay đổi golden chính."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_experiments import CheckpointMismatch, compare_prefix, record_failure


def main():
    with TemporaryDirectory(dir=ROOT/'build') as work:
        expected = Path(work)/'golden.csv'
        actual = Path(work)/'actual.csv'
        lines = ['t,op,kind,head,index,valid_length,dtype,value']
        lines += [f'0,0,output,-1,{i},1,SPIKE,0' for i in range(1502)]
        expected.write_text('\n'.join(lines))
        actual.write_text(expected.read_text())
        assert compare_prefix(expected, actual, 1) == 1502
        lines[3] = lines[3][:-1] + '1'
        lines.pop()
        actual.write_text('\n'.join(lines))
        manifest = {'failures': []}
        with ProcessPoolExecutor(max_workers=1) as pool:
            try:
                pool.submit(compare_prefix, expected, actual, 1, 'probe').result()
            except CheckpointMismatch as error:
                record_failure(manifest, error)
            else:
                raise AssertionError('Expected a value mismatch and a missing row')
        assert manifest['status'] == 'FAIL' and manifest['mismatches'] == 2
        details = manifest['failures'][0]
        assert details['config_id'] == 'probe' and details['first_mismatch']['row'] == 3
        assert details['compared_rows'] == 1502
        actual.write_text('invalid header\n')
        try:
            compare_prefix(expected, actual, 1)
        except ValueError as error:
            record_failure(manifest, error)
        else:
            raise AssertionError('Malformed header must be rejected')
        assert manifest['status'] == 'FAIL' and manifest['mismatches'] is None
        print('PASS mismatch reporting: two differing rows, first position and null for setup errors.')


if __name__ == '__main__':
    main()
