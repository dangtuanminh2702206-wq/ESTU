"""Chạy DSE thật, kiểm chứng độc lập rồi mới công bố CSV và biểu đồ."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
import gzip
import hashlib
from itertools import takewhile, zip_longest
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tests'))
from dse_checks import verify_dse_reports
from reference import expected_records

if __package__:
    from . import studies
else:
    import studies


@dataclass(frozen=True)
class Configuration:
    config_id: str = 'baseline'
    factor: str = 'baseline'
    tile_m: int = 8
    tile_k: int = 32
    history_tile: int = 32
    buffer_kb: int = 4
    local_buffer_kb: int = 8
    dataflow: str = 'baseline'
    pe_rows: int = 1
    pe_cols: int = 1
    mac_lanes_per_pe: int = 1
    and_lanes_per_pe: int = 1
    timesteps: int = 200


def configurations():
    """OFAT trước; nhóm kết hợp ghi nhãn riêng để không so lẫn yếu tố."""
    base = Configuration()
    result = [base]
    for factor, prefix, field, values in (
            ('tile_m', 'm', 'tile_m', (4, 16, 32)),
            ('tile_k', 'k', 'tile_k', (16, 64, 128)),
            ('history_tile', 'h', 'history_tile', (8, 16, 64, 128, 200)),
            ('buffer', 'buffer', 'buffer_kb', (1, 16, 32, 64)),
            ('mac_lanes', 'mac', 'mac_lanes_per_pe', (2, 4)),
            ('and_lanes', 'and', 'and_lanes_per_pe', (2, 4)),
            ('timesteps', 't', 'timesteps', (1, 10, 50, 100))):
        result.extend(replace(base, config_id=f'{prefix}{value}', factor=factor,
                              **{field: value}) for value in values)
    for flow in ('is', 'ws', 'os'):
        result.append(replace(base, config_id=flow, factor='dataflow', dataflow=flow))
    for width in (2, 4, 8, 16):
        result.append(replace(base, config_id=f'pe{width}', factor='pe_array',
                              pe_rows=width, pe_cols=width))
    for rows, cols in ((2, 8), (8, 2)):
        result.append(replace(base, config_id=f'pe{rows}x{cols}', factor='pe_shape',
                              pe_rows=rows, pe_cols=cols))
    result.append(replace(base, config_id='lanes4', factor='both_lanes',
                          mac_lanes_per_pe=4, and_lanes_per_pe=4))
    for kb in (1, 4, 16, 32, 64):
        result.append(replace(base, config_id=f'ws_local{kb}', factor='ws_local_buffer',
                              dataflow='ws', local_buffer_kb=kb))
    for flow in ('baseline', 'is', 'os'):
        result.append(replace(base, config_id=f'{flow}_local64', factor='flow_local64',
                              dataflow=flow, local_buffer_kb=64))
    for kb in (1, 2):
        result.append(replace(base, config_id=f'is_spill{kb}', factor='is_spill',
                              dataflow='is', tile_m=32, tile_k=16, local_buffer_kb=kb))
    for flow, width, lanes in (('is', 4, 2), ('ws', 8, 4), ('os', 4, 4)):
        result.append(replace(base, config_id=f'combined_{flow}', factor='combined',
                              dataflow=flow, tile_m=16, tile_k=64, history_tile=64,
                              pe_rows=width, pe_cols=width, mac_lanes_per_pe=lanes,
                              and_lanes_per_pe=lanes, local_buffer_kb=64 if flow == 'ws' else 8))
    # Mỗi cấu hình chỉ chạy một lần, kể cả khi nhiều biểu đồ dùng chung.
    for width in studies.PE_WIDTHS:
        for tile_m in studies.TILE_M:
            if tile_m != base.tile_m:
                result.append(replace(base, config_id=studies.pe_tile_id(width, tile_m),
                                      factor='pe_tile', pe_rows=width, pe_cols=width, tile_m=tile_m))
    for kb in studies.WS_CAPACITIES:
        if kb not in (32, 64):
            result.append(replace(base, config_id=f'ws_local{kb}', factor='ws_threshold',
                                  dataflow='ws', local_buffer_kb=kb))
    for key, (m, k, flow) in studies.CONTROLLED.items():
        result.append(replace(base, config_id=key, factor='controlled',
                              tile_m=m, tile_k=k, dataflow=flow,
                              pe_rows=16, pe_cols=16, local_buffer_kb=64))
    assert len({c.config_id for c in result}) == len(result)
    assert len({replace(c, config_id='', factor='') for c in result}) == len(result)
    return result


CONFIGS = configurations()


def digest_stream(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024*1024), b''):
        digest.update(chunk)
    return digest.hexdigest()


def file_hash(path):
    with path.open('rb') as stream:
        return digest_stream(stream)


def compress_verified(path):
    """Chỉ bỏ CSV sau khi giải nén đọc lại và khớp SHA-256 toàn file."""
    before = file_hash(path)
    target = Path(str(path)+'.gz')
    with path.open('rb') as source, gzip.open(target, 'wb', compresslevel=3) as output:
        shutil.copyfileobj(source, output, length=1024*1024)
    with gzip.open(target, 'rb') as stream:
        assert digest_stream(stream) == before, f'Gzip roundtrip failed: {path}'
    size = path.stat().st_size
    path.unlink()
    return {'file': target.name, 'uncompressed_bytes': size,
            'compressed_bytes': target.stat().st_size, 'uncompressed_sha256': before}


class CheckpointMismatch(AssertionError):
    """Giữ số dòng khác nhau trong cấu hình lỗi và dòng đầu tiên để tái hiện."""


def compare_prefix(golden, checkpoint, timesteps, config_id=None):
    with golden.open(newline='', encoding='utf-8') as left, checkpoint.open(
            newline='', encoding='utf-8') as right:
        expected, observed = csv.reader(left), csv.reader(right)
        header = next(expected, None)
        if not header or header != next(observed, None):
            raise ValueError('Checkpoint header mismatch')
        prefix = takewhile(lambda row: int(row[0]) < timesteps, expected)
        count = mismatches = 0
        first = None
        for wanted, actual in zip_longest(prefix, observed):
            count += 1
            if wanted != actual:
                mismatches += 1
                if first is None:
                    first = {'row': count, 'expected': wanted, 'actual': actual}
    if mismatches:
        # Chỉ truyền dữ liệu đơn giản để ngoại lệ qua được ProcessPoolExecutor.
        raise CheckpointMismatch('Checkpoint mismatch', config_id, mismatches, count, first)
    if count != 1498*timesteps + 2*timesteps*(timesteps+1):
        raise ValueError(f'Unexpected checkpoint length: {count}')
    return count


def record_failure(manifest, error):
    manifest.update(status='FAIL', mismatches=None)
    failure = {'type': type(error).__name__, 'reason': str(error)}
    if isinstance(error, CheckpointMismatch):
        _, config_id, mismatches, compared, first = error.args
        manifest['mismatches'] = mismatches
        failure.update(config_id=config_id, mismatches=mismatches,
                       compared_rows=compared, first_mismatch=first)
    manifest['failures'].append(failure)


def write_csv(path, rows):
    if not rows:
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')


def command_for(config, binary, directory):
    try:
        path = str(directory.relative_to(ROOT))
    except ValueError:
        path = str(directory)
    command = [str(binary), 'data', str(config.timesteps), '--input', 'binary',
               '--config-id', config.config_id, '--dataflow', config.dataflow,
               '--stats-dir', path, '--checkpoints', str(Path(path)/'checkpoints.csv')]
    options = {'tile-m': config.tile_m, 'tile-k': config.tile_k,
               'history-tile': config.history_tile, 'buffer-kb': config.buffer_kb,
               'local-buffer-kb': config.local_buffer_kb, 'pe-rows': config.pe_rows,
               'pe-cols': config.pe_cols, 'mac-lanes': config.mac_lanes_per_pe,
               'and-lanes': config.and_lanes_per_pe}
    for option, value in options.items():
        command.extend([f'--{option}', str(value)])
    return command


def report(output, rows, manifest):
    lines = ['# Kết quả khảo sát ESTU DSE', '',
             f'Có **{len(rows)} cấu hình đã chạy và vượt qua kiểm chứng**. '
             f'Tổng cộng {sum(r["compared_values"] for r in rows):,} giá trị checkpoint được so với '
             'upstream + Python độc lập; không tạo golden từ C.', '',
             'MB = 1.000.000 byte; KB cấu hình = 1024 byte. Baseline OFAT: M8/K32/H32, '
             'shared 4 KiB, local 8 KiB, PE 1×1, MAC/AND lane 1, T200; chế độ quick dùng T10. '
             'Nhóm kết hợp và nhóm local64 được ghi riêng.', '',
             '| Cấu hình | T | Flow | M/K/H | Shared/local KiB | PE | MAC/AND | '
             'DRAM đọc/ghi MB | Load/store | PE steps | Utilization | Spill |',
             '|---|---:|---|---|---|---|---|---|---|---:|---:|---:|']
    for r in rows:
        lines.append(f'| {r["config_id"]} | {r["timesteps"]} | {r["dataflow"]} | '
                     f'{r["tile_m"]}/{r["tile_k"]}/{r["history_tile"]} | '
                     f'{r["buffer_kb"]}/{r["local_buffer_kb"]} | '
                     f'{r["pe_rows"]}×{r["pe_cols"]} | '
                     f'{r["mac_lanes_per_pe"]}/{r["and_lanes_per_pe"]} | '
                     f'{r["dram_read_MB"]:.6f}/{r["dram_write_MB"]:.6f} | '
                     f'{r["load_calls"]}/{r["write_calls"]} | {r["pe_compute_steps"]} | '
                     f'{r["pe_utilization"]:.2%} | {r["partial_sum_spill_count"]} |')
    by_id = {r['config_id']: r for r in rows}
    base = by_id.get('baseline')
    lines += studies.study_report(by_id)
    if base:
        lines += ['', '## Đọc các xu hướng', '']
        lines.append(f'Baseline: {base["load_calls"]:,} load, {base["write_calls"]:,} store, '
                     f'{base["compute_tile_calls"]:,} compute tile; DRAM đọc '
                     f'{base["dram_read_MB"]:.6f} MB, ghi {base["dram_write_MB"]:.6f} MB. '
                     'Số lần gọi và số byte là hai đại lượng khác nhau.')
        explanations = {
            'tile_m': 'M lớn tạo ít nhóm đầu ra, giảm lượt gọi; working set và thứ tự LRU '
                      'đổi nên DRAM không nhất thiết giảm.',
            'tile_k': 'K lớn giảm lượt chia reduction. Cache line tái sử dụng và phép cộng dồn '
                      'quyết định traffic; số phép toán thực hiện không đổi.',
            'history_tile': 'H lớn gom nhiều token trong một lần QK/Attention, giảm lời gọi '
                            'nhưng cần working set lớn hơn.',
            'buffer': 'Shared cache lớn giữ nhiều cache line, có thể giảm refill/dirty eviction '
                      'và đánh đổi bằng SRAM lớn hơn.',
            'pe_array': 'Array lớn giảm số nhóm cấp việc lý tưởng; đuôi tensor và zero skipping '
                        'có thể giảm utilization.',
            'mac_lanes': 'MAC lane chia reduction rộng hơn cho Dense/Attention; QK vẫn dùng AND lane riêng.',
            'and_lanes': 'AND lane chỉ đổi ánh xạ QK; số AND/add được thực hiện giữ nguyên.',
            'timesteps': 'T làm QK/Attention tăng theo tổng history 1+2+…+T; Dense/LIF tăng tuyến tính.',
        }
        for factor, reason in explanations.items():
            group = [r for r in rows if r['factor'] == factor]
            if group:
                points = '; '.join(f'{r["config_id"]}: {r["pe_compute_steps"]:,} steps, '
                                   f'{r["dram_read_MB"]+r["dram_write_MB"]:.6f} MB DRAM'
                                   for r in [base, *group])
                lines += ['', f'- **{factor}:** {reason} Đã đo: {points}.']
    flows = [r for r in rows if r['factor'] == 'dataflow']
    if flows:
        lines += ['', '- **IS/WS/OS, local 8 KiB:** ' + '; '.join(
            f'{r["config_id"]}: load={r["load_calls"]:,}, input reuse={r["input_reuse_count"]:,}, '
            f'weight reuse={r["weight_reuse_count"]:,}, spill={r["partial_sum_spill_count"]:,}'
            for r in flows)+'. IS giữ input tile, WS giữ weight tile theo local LRU qua '
            'các lần dùng, OS giữ accumulator qua reduction; vẫn giữ phụ thuộc theo timestep.']
    if 'ws' in by_id and 'ws_local64' in by_id:
        a, b = by_id['ws'], by_id['ws_local64']
        lines += ['', f'- **WS local 8/64 KiB:** weight reuse lần lượt '
                  f'{a["weight_reuse_count"]:,}/{b["weight_reuse_count"]:,}; tổng DRAM '
                  f'{a["dram_read_MB"]+a["dram_write_MB"]:.6f}/'
                  f'{b["dram_read_MB"]+b["dram_write_MB"]:.6f} MB. '
                  'WS chỉ có lợi khi trọng số còn tồn tại tới lần dùng tiếp theo.']
    if 'is' in by_id and 'baseline' in by_id:
        a, b = by_id['baseline'], by_id['is']
        lines += ['', f'- **Reuse không đồng nghĩa giảm DRAM:** baseline/IS có logical read '
                  f'{a["logical_read_bytes"]:,}/{b["logical_read_bytes"]:,} byte, nhưng DRAM read '
                  f'{a["dram_read_MB"]:.6f}/{b["dram_read_MB"]:.6f} MB. '
                  'IS đổi K ra vòng ngoài. Với K32 và cache line64B, hai nửa cùng một hàng W '
                  'có thể được truy cập cách xa nhau qua nhiều output tile. Cache4KiB có thể '
                  'đẩy nửa đã nạp trước khi dùng nửa còn lại; Dense OS dùng các K tile của '
                  'cùng nhóm output gần nhau hơn. Đối chiếu per-op misses và trace thay vì '
                  'suy ra DRAM từ số load hoặc số byte logical.']
    spill = [r for r in rows if r['factor'] == 'is_spill']
    if spill:
        lines += ['', '- **Partial sum khi thiếu local:** '+ '; '.join(
            f'{r["config_id"]}: {r["partial_sum_spill_count"]:,} spill, '
            f'{r["partial_sum_reload_count"]:,} reload, '
            f'{r["partial_sum_read_bytes"]+r["partial_sum_write_bytes"]:,} byte partial sum'
            for r in spill)+'. Các transfer đến từ lịch thực thi thật.']
    lines += ['', '## Giới hạn và cách đánh giá', '',
              '- Không chọn cấu hình tốt nhất theo một counter: giảm DRAM có thể cần local lớn; '
              'giảm PE steps có thể cần nhiều PE/lane và utilization thấp hơn.',
              '- PE steps là nhóm cấp việc đồng bộ lý tưởng của Dense/QK/Attention, không phải '
              'chu kỳ FPGA đo được. Sum/LIF/decoder vẫn scalar. CPU time có trace/checkpoint '
              'không được dùng để suy ra FPGA latency hoặc công suất.',
              '- Cache software fully associative LRU, write-back/write-allocate, line64B, '
              'bao gồm final dirty flush; chưa có DRAM controller, NoC hoặc pipeline.',
              '- Spike chiếm một byte; PE operand delivery unicast, chưa multicast. '
              'Tăng PE không tự giảm byte operand.',
              '- Chỉ so phép toán giữa các cấu hình cùng T/fixture. Biểu đồ chỉ dùng các điểm '
              'đã chạy trong CSV, không nội suy.',
              '- Trace/checkpoint nén gzip sau kiểm chứng và kiểm tra roundtrip SHA-256.', '',
              f'Trạng thái: **{manifest["status"]}**. Xem verification.json, commands.json '
              'và run_log.txt từng cấu hình.']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def run_one(job):
    """Chạy và kiểm tra riêng một cấu hình. Chỉ tiến trình chính ghi bảng tổng hợp."""
    config, command, directory, oracle, keep_csv = job
    run = subprocess.run(command, cwd=ROOT, text=True, capture_output=True,
                         encoding='utf-8', errors='replace')
    (directory/'run_log.txt').write_text(run.stdout+run.stderr, encoding='utf-8')
    assert run.returncode == 0, (config.config_id, run.returncode, run.stderr)
    count = compare_prefix(oracle, directory/'checkpoints.csv', config.timesteps, config.config_id)
    summary = verify_dse_reports(directory, golden=False, check_baseline=(config == Configuration()))
    archives = []
    if not keep_csv:
        for name in ('execution_trace.csv', 'pe_trace.csv', 'dataflow_trace.csv', 'checkpoints.csv'):
            archives.append(compress_verified(directory/name))
    return config, directory, count, summary, archives


def verified_runs(jobs, workers):
    if workers == 1:
        yield from map(run_one, jobs)
        return
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        # map giữ thứ tự cấu hình trong CSV ngay cả khi thời gian chạy khác nhau.
        yield from pool.map(run_one, jobs)


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--quick', action='store_true', help='7 cấu hình T10.')
    mode.add_argument('--full', action='store_true', help=f'Toàn bộ {len(CONFIGS)} cấu hình.')
    mode.add_argument('--study', choices=studies.STUDIES,
                      help='Chọn nhóm khảo sát ở T=200. controlled giữ nguyên phần cứng khi đổi M, WS và K.')
    parser.add_argument('--only', choices=[c.config_id for c in CONFIGS])
    parser.add_argument('--output', type=Path, default=ROOT/'results/dse')
    parser.add_argument('--keep-csv', action='store_true')
    parser.add_argument('--jobs', type=int, default=1, help='Số cấu hình chạy song song (mặc định 1).')
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error(f'Thư mục đã có dữ liệu; chọn --output mới để giữ kết quả cũ: {output}')
    binary = ROOT/'build'/('estu_sim.exe' if os.name == 'nt' else 'estu_sim')
    if not binary.is_file():
        parser.error('Chưa có build/estu_sim; chạy python build.py trước.')
    selected = CONFIGS
    if args.quick:
        ids = {'baseline', 'is', 'ws', 'os', 'ws_local64', 'pe4', 'is_spill1'}
        selected = [replace(c, timesteps=10) for c in CONFIGS if c.config_id in ids]
    if args.study:
        by_id = {c.config_id: c for c in CONFIGS}
        selected = [by_id[key] for key in studies.STUDIES[args.study]]
    if args.only:
        selected = [c for c in selected if c.config_id == args.only]
        if not selected:
            parser.error('Cấu hình --only không có trong nhóm đã chọn.')
    output.mkdir(parents=True, exist_ok=True)
    manifest = {'status': 'RUNNING', 'mode': args.study or ('quick' if args.quick else 'full'),
                'planned_configurations': len(selected), 'verified_configurations': 0,
                'configurations': [], 'failures': [], 'mismatches': None,
                'binary_sha256': file_hash(binary),
                'golden_sha256': file_hash(ROOT/'tests/data/golden_official.csv'),
                'scope': 'one official input/weights; modeled memory and ideal PE issue groups'}
    write_json(output/'verification.json', manifest)
    commands, rows, op_rows = [], [], []
    try:
        oracle = output/'golden_reference.csv'
        print('Creating independent upstream + Python checkpoint oracle...', flush=True)
        with oracle.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream, lineterminator='\n')
            writer.writerow(['t', 'op', 'kind', 'head', 'index', 'valid_length', 'dtype', 'value'])
            writer.writerows(expected_records(ROOT/'data', ROOT/'tests/data/golden_official.csv'))
        useful_by_t = {}
        jobs = []
        for config in selected:
            directory = output/config.config_id
            directory.mkdir()
            command = command_for(config, binary, directory)
            commands.append({'configuration': asdict(config), 'cwd': str(ROOT), 'argv': command})
            jobs.append((config, command, directory, oracle, args.keep_csv))
        write_json(output/'commands.json', commands)
        for index, result in enumerate(verified_runs(jobs, args.jobs), 1):
            config, directory, count, summary, archives = result
            print(f'[{index}/{len(selected)}] {config.config_id}, T={config.timesteps}', flush=True)
            useful = tuple(summary[key] for key in ('total_mul', 'total_add', 'total_bit_and',
                                                   'logical_popcount16', 'lif_calls'))
            if config.timesteps in useful_by_t:
                assert useful == useful_by_t[config.timesteps], 'Useful arithmetic changed with mapping'
            else:
                useful_by_t[config.timesteps] = useful
            row = {**asdict(config), **summary, 'compared_values': count, 'mismatches': 0,
                   'verification': 'PASS', 'independent_cache_replay': 'PASS',
                   'independent_pe_mapping': 'PASS', 'independent_dataflow_replay': 'PASS'}
            if config.config_id in studies.PE_IDS + studies.FIXED_IDS:
                active, _, _ = studies.slot_breakdown(row)
                assert abs(active - 100*summary['pe_utilization']) < 1e-7, config.config_id
            rows.append(row)
            with (directory/'op_stats.csv').open(newline='', encoding='utf-8') as stream:
                for op in csv.DictReader(stream):
                    slots = int(op['pe_active_slots']) + int(op['pe_idle_slots'])
                    op_rows.append({**asdict(config), **op,
                                    'dram_read_MB': int(op['dram_read_bytes'])/1e6,
                                    'dram_write_MB': int(op['dram_write_bytes'])/1e6,
                                    'pe_utilization': int(op['pe_active_slots'])/slots if slots else 0,
                                    'mismatches': 0, 'verification': 'PASS'})
            write_csv(output/'experiment_results.csv', rows)
            write_csv(output/'experiment_op_results.csv', op_rows)
            manifest['configurations'].append({'config_id': config.config_id, 'status': 'PASS',
                                               'timesteps': config.timesteps,
                                               'compared_values': count, 'mismatches': 0,
                                               'archives': archives})
            manifest['verified_configurations'] = len(rows)
            write_json(output/'verification.json', manifest)
            print(f'  PASS: {count:,} values; independent cache/PE/dataflow PASS; '
                  f'DRAM {summary["dram_read_MB"]:.6f}/{summary["dram_write_MB"]:.6f} MB; '
                  f'PE steps {summary["pe_compute_steps"]:,}.', flush=True)
        subprocess.run([sys.executable, str(ROOT/'scripts/plot_results.py'),
                        '--input', str(output/'experiment_results.csv'),
                        '--op-input', str(output/'experiment_op_results.csv'),
                        '--output', str(output/'plots')], cwd=ROOT, check=True)
        if not args.keep_csv:
            manifest['golden_archive'] = compress_verified(oracle)
        manifest.update(status='PASS', mismatches=0, total_compared_values=sum(r['compared_values'] for r in rows),
                        invariant_useful_arithmetic_by_t='PASS', cache_replay='PASS',
                        pe_mapping='PASS', dataflow_replay='PASS', plots='PASS')
        report(output, rows, manifest)
        write_json(output/'verification.json', manifest)
        print(f'DSE PASS: {len(rows)} configurations; {output}', flush=True)
    except Exception as error:
        record_failure(manifest, error)
        write_json(output/'verification.json', manifest)
        (output/'failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
        if rows:
            report(output, rows, manifest)
        raise


if __name__ == '__main__':
    main()
