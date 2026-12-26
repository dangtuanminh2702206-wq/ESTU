"""Vẽ các điểm DSE đã chạy từ CSV; không nội suy hoặc tạo điểm giả."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MPL_CACHE = ROOT/'build/matplotlib'
MPL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR', str(MPL_CACHE))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

if __package__:
    from . import studies
else:
    import studies

COLORS = ['#2369a5', '#e39439', '#378c6b', '#ad5c86']


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def number(row, key):
    return float(row[key])


def vn(value, decimals=0):
    """Định dạng số trên hai hình phục vụ báo cáo tiếng Việt."""
    return f'{value:,.{decimals}f}'.translate(str.maketrans(',.', '.,'))


INK = '#112e48'
TEAL = '#08796e'
GREY = '#536c81'
GOLD = '#efae51'
PALE = '#bbcddd'


def study_figure(label, title, subtitle, note):
    fig = plt.figure(figsize=(16, 9), facecolor='white')
    fig.text(.055, .921, label, fontsize=14, color='#9e2636', weight='bold')
    fig.text(.054, .831, title, fontsize=27, color=INK, weight='bold')
    fig.text(.055, .765, subtitle, fontsize=16, color=GREY)
    fig.text(.055, .053, note, fontsize=12, color=GREY)
    return fig


def plot_pe_tiles(rows):
    """Cùng số vị trí hữu ích, nhưng PE có thể bỏ qua số 0 hoặc thiếu dữ liệu hợp lệ."""
    metrics = [studies.slot_breakdown(r) for r in rows]
    ref = {r['config_id']: int(r['pe_compute_steps']) for r in rows}
    start, end = ref['pe16'], ref['pe16_m16']
    title = 'Ảnh hưởng của tile M đến mức sử dụng PE'
    percent = 100 * abs(end - start) / start
    fig = study_figure(
        'ESTU    /    01     TILE VÀ PE ARRAY', title,
        f'Khi M tăng từ 8 lên 16, số bước trên PE 16×16 giảm {vn(percent, 2)}% '
        f'(từ {vn(start)} xuống {vn(end)}).' if end < start else
        f'PE 16×16 cần {vn(start)} bước ở M = 8 và {vn(end)} bước ở M = 16.',
        'T = 200   •   Baseline, K = H = 32, cache chung 4 KiB, bộ đệm cục bộ 8 KiB   •   '
        'Bước PE tính theo lịch lý tưởng, chưa quy đổi thành chu kỳ FPGA.')
    ax = fig.add_axes([.192, .221, .602, .424])
    y = np.arange(len(rows))[::-1]
    left = np.zeros(len(rows))
    for i, (color, label) in enumerate(((TEAL, 'Thực hiện phép tính'),
                                        (PALE, 'Bỏ qua do giá trị 0'),
                                        (GOLD, 'Trống do kích thước tile hoặc tensor'))):
        widths = np.array([m[i] for m in metrics])
        ax.barh(y, widths, left=left, height=.68, color=color, label=label)
        for pos, offset, width in zip(y, left, widths):
            small = width < 8
            ax.text(101 if small else offset + width / 2, pos, vn(width, 2) + '%',
                    va='center', ha='left' if small else 'center',
                    color='#86540a' if small else ('white' if i == 0 else INK),
                    fontsize=12 if small else 14, weight='bold')
        left += widths
    ax.set(xlim=(0, 100), ylim=(-.5, len(rows)-.5), xticks=[], yticks=[])
    ax.set_frame_on(False)
    for x, header, ha in ((.055, 'PE Array', 'left'), (.15, 'M', 'center'),
                          (.192, 'Tỷ lệ trên tổng số vị trí PE', 'left'), (.945, 'Bước PE', 'right')):
        fig.text(x, .668, header, color=GREY, weight='bold', fontsize=14, ha=ha)
    for pos, r in zip(y, rows):
        height = .221 + .424*(pos+.5)/len(rows)
        for x, text, ha in ((.055, f"{r['pe_rows']}×{r['pe_cols']}", 'left'),
                            (.15, r['tile_m'], 'center'),
                            (.945, vn(int(r['pe_compute_steps'])), 'right')):
            fig.text(x, height, text, ha=ha, va='center', fontsize=15, color=INK, weight='bold')
    fig.legend(loc='lower center', bbox_to_anchor=(.5, .116), frameon=False, ncol=3,
               labelcolor=INK, handlelength=1.4, fontsize=14)
    return fig, title


def plot_ws_capacity(rows):
    """Hiển thị đúng các dung lượng đã chạy. Không nội suy giữa hai cột."""
    traffic = [studies.dram_mb(r) for r in rows]
    reuse = [int(r['weight_reuse_count']) for r in rows]
    first = next((i for i, count in enumerate(reuse) if count), None)
    best = traffic.index(min(traffic))
    title = 'Dung lượng bộ đệm và tái sử dụng trọng số trong WS'
    if first is not None:
        title = f"WS bắt đầu tái sử dụng trọng số ở {rows[first]['local_buffer_kb']} KiB"
    fig = study_figure(
        'ESTU    /    02     WEIGHT STATIONARY', title,
        f"Trong các mức đã đo, {rows[best]['local_buffer_kb']} KiB là dung lượng nhỏ nhất "
        f"đạt lưu lượng DRAM thấp nhất ({vn(traffic[best], 3)} MB).",
        'T = 200   •   PE 1×1, M = 8, K = H = 32, cache chung 4 KiB   •   '
        'Các cột là từng mức dung lượng đã đo. 1 MB = 1.000.000 byte.')
    ax = fig.add_axes([.081, .303, .864, .321])
    x = np.arange(len(rows))
    colors = [TEAL if v == min(traffic) else GOLD if count else PALE
              for v, count in zip(traffic, reuse)]
    ax.bar(x, traffic, .68, color=colors)
    ax.set_xlim(-.6, len(rows)-.4)
    ax.set_ylim(0, max(traffic)*1.19)
    ax.set_xticks(x, [r['local_buffer_kb'] for r in rows], color=INK, fontsize=14)
    ax.locator_params(axis='y', nbins=5, integer=True)
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#e0e7ed')
    ax.tick_params(length=0, pad=10, labelsize=13)
    ax.set_frame_on(False)
    for i, value in enumerate(traffic):
        ax.text(i, value + max(traffic)*.035, vn(value, 2), color=INK, weight='bold',
                fontsize=13, ha='center')
        ax.text(i, -.55, vn(reuse[i]), color=TEAL if reuse[i] else GREY, weight='bold',
                fontsize=13, ha='center', transform=ax.get_xaxis_transform())
    fig.text(.055, .667, 'Tổng DRAM đọc và ghi (MB)', color=INK, weight='bold', fontsize=15)
    fig.text(.055, .208, 'Dung lượng cục bộ (KiB)', color=GREY, fontsize=13)
    fig.text(.055, .165, 'Số lần tái sử dụng trọng số tại từng mức', color=INK, weight='bold', fontsize=13)
    return fig, title


def plot_controlled(rows):
    """Đọc/ghi DRAM và số bước PE dưới cùng một giới hạn tài nguyên."""
    title = 'So sánh bốn cấu hình trên cùng PE Array 16×16'
    fig = study_figure('THỰC NGHIỆM A–D', title,
                       '200 timestep, H = 32, cache 4 KiB, local buffer 64 KiB, một lane trên mỗi PE.',
                       'Mỗi cặp liền nhau chỉ thay đổi M, dataflow hoặc K. Số bước PE là kết quả mô phỏng, chưa tính độ trễ bộ nhớ.')
    labels = [f"{name}   {r['dataflow'].upper()}\nM={r['tile_m']}, K={r['tile_k']}"
              for name, r in zip('ABCD', rows)]
    ix = np.arange(len(rows))
    ax = fig.add_axes([.067, .235, .393, .405])
    pe = fig.add_axes([.555, .235, .397, .405])
    reads = np.array([int(r['dram_read_bytes']) / 1e6 for r in rows])
    writes = np.array([int(r['dram_write_bytes']) / 1e6 for r in rows])
    steps = [int(r['pe_compute_steps']) for r in rows]
    ax.bar(ix, reads, .60, color=COLORS[0], label='Đọc')
    ax.bar(ix, writes, .60, bottom=reads, color=GOLD, label='Ghi')
    ax.legend(loc='lower right', bbox_to_anchor=(1.02, 1.01), ncol=2,
              frameon=False, fontsize=12, handlelength=1)
    pe.bar(ix, steps, .60, color=TEAL)
    for panel, values, caption, digits in (
            (ax, reads + writes, 'DRAM (MB)', 3), (pe, steps, 'Số bước PE', 0)):
        panel.set_title(caption, loc='left', pad=23, color=INK, fontsize=17, weight='bold')
        panel.set_xticks(ix, labels, fontsize=11, color=INK)
        panel.tick_params(axis='x', pad=9, length=0)
        panel.grid(axis='y', color='#dee7ee')
        panel.spines[['left', 'bottom']].set_visible(False)
        panel.set_ylim(0, max(values)*1.20)
        for j, val in enumerate(values):
            panel.text(j, val + max(values)*.028, vn(val, digits), ha='center',
                       fontsize=13, color=INK, weight='bold')
    return fig, title


def plot_controlled_calls(rows):
    title = 'Số lần gọi theo tile và tỷ lệ sử dụng PE'
    fig = study_figure('THỰC NGHIỆM A–D', title,
                       'Cùng 200 timestep, PE 16×16, cache 4 KiB, local buffer 64 KiB, H = 32.',
                       'Compute tính theo tile, gồm cả Sum và LIF. PE utilization chỉ tính các phép Dense, QK và Score × V trên PE.')
    ax = fig.add_axes([.071, .23, .50, .41])
    pe = fig.add_axes([.65, .23, .30, .41])
    ix = np.arange(len(rows))
    for i, (key, label, color) in enumerate((('load_calls', 'Load', COLORS[0]),
                                             ('compute_tile_calls', 'Compute', TEAL),
                                             ('write_calls', 'Store', '#ac2746'))):
        vals = [int(r[key]) for r in rows]
        ax.bar(ix+(i-1)*.255, vals, .242, color=color, label=label)
    ax.legend(loc='lower left', bbox_to_anchor=(0, 1.02), ncol=3, frameon=False, fontsize=13)
    ax.set_ylabel('Số lần gọi', fontsize=13)
    vals = [100*float(r['pe_utilization']) for r in rows]
    pe.bar(ix, vals, .62, color=TEAL)
    pe.set_title('PE utilization (%)', fontsize=17, pad=22, color=INK, weight='bold')
    pe.set_ylim(0, 100)
    for i, val in enumerate(vals):
        pe.text(i, val+2, vn(val, 2)+'%', ha='center', fontsize=12, weight='bold', color=INK)
    for panel in (ax, pe):
        panel.set_xticks(ix, list('ABCD'), fontsize=14, weight='bold')
        panel.grid(axis='y', color='#dee7ee')
    fig.text(.055, .116, 'A  Baseline M=8, K=32        B  Baseline M=16, K=32        C  WS M=16, K=32        D  WS M=16, K=64', fontsize=15, color=INK)
    return fig, title


def save_studies(by_id, output, manifest):
    for name, keys, draw in (
            ('20_pe_tile_utilization', studies.PE_IDS, plot_pe_tiles),
            ('21_ws_buffer_threshold', studies.WS_IDS, plot_ws_capacity),
            ('22_controlled_dram_steps', studies.FIXED_IDS, plot_controlled),
            ('23_controlled_calls_utilization', studies.FIXED_IDS, plot_controlled_calls)):
        if not all(key in by_id for key in keys):
            manifest['skipped'].append({'plot': name, 'reason': 'Incomplete study'})
            continue
        group = [by_id[key] for key in keys]
        studies.check_conditions(group)
        fig, title = draw(group)
        target = output/(name+'.png')
        fig.savefig(target, dpi=150, facecolor='white')
        plt.close(fig)
        manifest['plots'].append({'file': target.name, 'config_ids': list(keys), 'title': title})


def finish(output, manifest):
    manifest['status'] = 'PASS'
    manifest['generated_plots'] = len(manifest['plots'])
    (output/'plot_manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False)+'\n',
                                            encoding='utf-8')
    print(f'Plots PASS: {len(manifest["plots"])} PNG; {len(manifest["skipped"])} groups unavailable.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT/'results/dse',
                        help='Thư mục DSE hoặc file experiment_results.csv.')
    parser.add_argument('--op-input', type=Path, help='Mặc định: experiment_op_results.csv cạnh input.')
    parser.add_argument('--output', type=Path, help='Mặc định: plots/ trong thư mục DSE đầu vào.')
    parser.add_argument('--studies-only', action='store_true',
                        help='Vẽ các nhóm khảo sát đầy đủ từ bảng tổng hợp.')
    args = parser.parse_args()
    if args.input.is_dir():
        args.input = args.input/'experiment_results.csv'
    if args.op_input is None:
        args.op_input = args.input.parent/'experiment_op_results.csv'
    if args.output is None:
        args.output = args.input.parent/('study_plots' if args.studies_only else 'plots')
    rows = read_csv(args.input)
    if not rows or any(r['verification'] != 'PASS' or int(r['mismatches']) != 0 for r in rows):
        parser.error('Expected verified configurations with zero mismatches')
    args.output.mkdir(parents=True, exist_ok=True)
    by_id = {r['config_id']: r for r in rows}
    if len(by_id) != len(rows):
        parser.error('Duplicate config_id in input')
    baseline = by_id.get('baseline', rows[0])
    timestep = int(baseline['timesteps'])
    manifest = {'source': str(args.input), 'source_sha256': hashlib.sha256(args.input.read_bytes()).hexdigest(),
                'status': 'RUNNING', 'plots': [], 'skipped': [],
                'scope': 'Only verified measured CSV points; ideal PE issue groups are not FPGA cycles.'}
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.axisbelow': True, 'savefig.dpi': 190})

    # Nhóm riêng không cần bảng per-op và không được tự chọn một baseline thay thế.
    if args.studies_only or any(set(by_id) == set(ids) for ids in studies.STUDIES.values()):
        save_studies(by_id, args.output, manifest)
        if not manifest['plots']:
            parser.error('No complete study in the input table')
        finish(args.output, manifest)
        return
    op_rows = read_csv(args.op_input)

    def fixed(**changes):
        labels = {'tile_m': 'M', 'tile_k': 'K', 'history_tile': 'H', 'buffer_kb': 'shared KiB',
                  'local_buffer_kb': 'local KiB', 'dataflow': 'flow', 'timesteps': 'T',
                  'pe_rows': 'PE rows', 'pe_cols': 'PE cols',
                  'mac_lanes_per_pe': 'MAC lanes', 'and_lanes_per_pe': 'AND lanes'}
        values = {k: baseline[k] for k in labels}
        values.update(changes)
        return ' | '.join(f'{labels[k]}={v}' for k, v in values.items() if v is not None)

    def ofat(factor, key):
        group = [r for r in rows if r['factor'] == factor and
                 (factor == 'timesteps' or int(r['timesteps']) == timestep)]
        if not group:
            return []
        if baseline not in group:
            group.append(baseline)
        return sorted(group, key=lambda r: number(r, key))

    def selected(ids):
        return [by_id[name] for name in ids if name in by_id]

    def save(fig, name, title, caption, sources):
        fig.suptitle(title, fontsize=15, fontweight='bold')
        fig.text(.5, .015, caption, ha='center', fontsize=8, wrap=True)
        fig.subplots_adjust(top=.86, bottom=.16, left=.095, right=.96)
        target = args.output/(name+'.png')
        fig.savefig(target, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        manifest['plots'].append({'file': target.name, 'config_ids': [r['config_id'] for r in sources],
                                  'title': title})

    def enough(name, group, minimum=2):
        if len(group) >= minimum:
            return True
        manifest['skipped'].append({'plot': name, 'reason': 'Not enough measured configurations in this subset'})
        return False

    def bars(ax, group, fields, ylabel, xlabel, labels=None, scales=None, stacked=False):
        x = np.arange(len(group), dtype=float)
        labels = labels or [r['config_id'] for r in group]
        width = .72/len(fields)
        bottom = np.zeros(len(group))
        for i, (field, legend) in enumerate(fields):
            scale = (scales or {}).get(field, 1)
            values = np.array([number(r, field)/scale for r in group])
            if stacked:
                ax.bar(x, values, .7, bottom=bottom, label=legend, color=COLORS[i % 4])
                bottom += values
            else:
                ax.bar(x+(i-(len(fields)-1)/2)*width, values, width,
                       label=legend, color=COLORS[i % 4])
        ax.set_xticks(x, labels, rotation=25 if max(map(len, labels), default=0) > 8 else 0,
                      ha='right' if max(map(len, labels), default=0) > 8 else 'center')
        ax.set_ylabel(ylabel)
        ax.set_xlabel(xlabel)
        ax.grid(axis='y', alpha=.2)
        ax.legend(loc='best', frameon=False)
        ax.set_ylim(bottom=0)

    calls = [('load_calls', 'Load'), ('write_calls', 'Store'), ('compute_tile_calls', 'Compute tile')]
    dram = [('dram_read_bytes', 'DRAM read'), ('dram_write_bytes', 'DRAM write')]
    dram_scales = {'dram_read_bytes': 1e6, 'dram_write_bytes': 1e6}
    # 1–2: thay M hoặc K, giữ toàn bộ phần còn lại như baseline.
    for index, factor, axis in ((1, 'tile_m', 'Output tile M'), (2, 'tile_k', 'Reduction tile K')):
        name = f'{index:02d}_{factor}_calls'
        group = ofat(factor, factor)
        if enough(name, group):
            fig, ax = plt.subplots(figsize=(10.8, 6.3))
            bars(ax, group, calls, 'Function calls', axis, [r[factor] for r in group])
            save(fig, name, f'{axis} and load/store/compute calls', fixed(**{factor: None}), group)
    # 3: H tác động cả logical transfer và DRAM; chúng không phải cùng một số byte.
    group = ofat('history_tile', 'history_tile')
    if enough('03_history_memory_traffic', group):
        fig, axes = plt.subplots(1, 2, figsize=(13, 6.3))
        labels = [r['history_tile'] for r in group]
        bars(axes[0], group, dram, 'DRAM transfer (MB)', 'History tile H', labels, dram_scales)
        bars(axes[1], group, [('logical_read_bytes', 'Logical read'), ('logical_write_bytes', 'Logical write')],
             'Requested tensor data (MB)', 'History tile H', labels,
             {'logical_read_bytes': 1e6, 'logical_write_bytes': 1e6})
        save(fig, '03_history_memory_traffic', 'History tile and memory traffic',
             fixed(history_tile=None)+'\nMB = 1,000,000 bytes; logical requests and DRAM transfers are separate levels.', group)
    # 4: hai chiều tile được khảo sát độc lập, không vẽ lẫn cấu hình kết hợp.
    groups = [ofat('tile_m', 'tile_m'), ofat('tile_k', 'tile_k')]
    if enough('04_tile_dram', [r for g in groups for r in g]):
        fig, axes = plt.subplots(1, 2, figsize=(13, 6.3))
        for ax, field, group in zip(axes, ('tile_m', 'tile_k'), groups):
            if group:
                bars(ax, group, dram, 'DRAM transfer (MB)', field, [r[field] for r in group], dram_scales)
        save(fig, '04_tile_dram', 'Output/reduction tile and DRAM read/write',
             fixed(tile_m=None, tile_k=None)+'\nLeft: vary M, K fixed at baseline. Right: vary K, M fixed at baseline.',
             list({r['config_id']: r for g in groups for r in g}.values()))
    group = ofat('buffer', 'buffer_kb')
    if enough('05_shared_buffer_dram', group):
        fig, ax = plt.subplots(figsize=(10.8, 6.3))
        bars(ax, group, dram, 'DRAM transfer (MB)', 'Shared cache data capacity (KiB)',
             [r['buffer_kb'] for r in group], dram_scales, stacked=True)
        save(fig, '05_shared_buffer_dram', 'Shared cache capacity and DRAM traffic', fixed(buffer_kb=None), group)
    # 6–8: cùng M/K/H, PE, T và dung lượng local, chỉ đổi chiến lược.
    flows = selected(('baseline', 'is', 'ws', 'os'))
    if enough('06_dataflow_calls', flows):
        fig, ax = plt.subplots(figsize=(10.8, 6.3))
        bars(ax, flows, calls, 'Function calls', 'Dataflow')
        save(fig, '06_dataflow_calls', 'Dataflow and load/store/compute calls', fixed(dataflow=None), flows)
    if enough('07_dataflow_dram', flows):
        fig, ax = plt.subplots(figsize=(10.8, 6.3))
        bars(ax, flows, dram, 'DRAM transfer (MB)', 'Dataflow', scales=dram_scales)
        save(fig, '07_dataflow_dram', 'Dataflow and DRAM read/write', fixed(dataflow=None), flows)
    if enough('08_dataflow_partial_sum', flows):
        fig, axes = plt.subplots(1, 2, figsize=(13, 6.3))
        bars(axes[0], flows, [('partial_sum_read_bytes', 'Partial sum read'),
                             ('partial_sum_write_bytes', 'Partial sum write')],
             'Partial sum transfer (bytes)', 'Dataflow')
        bars(axes[1], flows, [('partial_sum_spill_count', 'Spill'),
                             ('partial_sum_reload_count', 'Reload')], 'Calls', 'Dataflow')
        save(fig, '08_dataflow_partial_sum', 'Dataflow and partial sum traffic',
             fixed(dataflow=None)+'\nA zero bar is a measured zero; see local-capacity experiments for forced IS spills.', flows)
    arrays = ofat('pe_array', 'pe_rows')
    for index, field, legend, unit in ((9, 'pe_compute_steps', 'Issue groups', 'Ideal PE compute steps'),
                                      (10, 'pe_utilization', 'Active / allocated slots', 'PE utilization (%)')):
        name = f'{index:02d}_pe_array_'+('steps' if index == 9 else 'utilization')
        if enough(name, arrays):
            fig, ax = plt.subplots(figsize=(10.8, 6.3))
            bars(ax, arrays, [(field, legend)], unit, 'PE Array (rows × columns)',
                 [f'{r["pe_rows"]}×{r["pe_cols"]}' for r in arrays],
                 {field: .01} if index == 10 else None)
            save(fig, name, 'PE Array and '+('compute steps' if index == 9 else 'utilization'),
                 fixed(pe_rows=None, pe_cols=None)+'\nIdeal issue groups are not measured FPGA clock cycles.', arrays)
    macs, ands = ofat('mac_lanes', 'mac_lanes_per_pe'), ofat('and_lanes', 'and_lanes_per_pe')
    if enough('11_pe_compute_width', macs+ands):
        fig, axes = plt.subplots(1, 2, figsize=(13, 6.3))
        for ax, group, field, label in ((axes[0], macs, 'mac_lanes_per_pe', 'MAC lanes / PE'),
                                        (axes[1], ands, 'and_lanes_per_pe', 'AND lanes / PE')):
            if group:
                bars(ax, group, [('pe_compute_steps', 'Whole-model PE issue groups')],
                     'Ideal PE compute steps', label, [r[field] for r in group])
        save(fig, '11_pe_compute_width', 'PE lane width and ideal compute steps',
             fixed(mac_lanes_per_pe=None, and_lanes_per_pe=None)+
             '\nLeft: vary MAC lanes, AND fixed. Right: vary AND lanes, MAC fixed. No cycle-model claim.',
             list({r['config_id']: r for r in macs+ands}.values()))
    # 12–13: số liệu theo op_id lấy trực tiếp từ bảng per-op của baseline.
    ops = sorted([r for r in op_rows if r['config_id'] == baseline['config_id']], key=lambda r: int(r['op']))
    assert len(ops) == 26, 'Expected all 26 baseline operation rows'
    fig, ax = plt.subplots(figsize=(14, 6.3))
    bars(ax, ops, [('total_mul', 'Multiply'), ('total_add', 'Add'), ('total_bit_and', 'AND')],
         'Executed operations', 'ESTU op_id', [r['op'] for r in ops])
    save(fig, '12_operations_by_op', 'Executed operation count by op_id',
         fixed()+'\nLogical popcount16 is descriptive and is not added again to AND/add.', [baseline])
    fig, ax = plt.subplots(figsize=(14, 6.3))
    bars(ax, ops, dram, 'DRAM transfer (MB)', 'ESTU op_id', [r['op'] for r in ops],
         dram_scales, stacked=True)
    save(fig, '13_memory_by_op', 'DRAM read/write traffic by op_id',
         fixed()+'\nIncludes dirty writeback and final flush attributed to the last writer.', [baseline])
    workloads = ofat('timesteps', 'timesteps')
    if enough('14_timestep_history_workload', workloads):
        fig, axes = plt.subplots(1, 2, figsize=(13, 6.3))
        # Tổng hữu ích và DRAM thực đo tại từng T; không nối điểm bằng đường nội suy.
        bars(axes[0], workloads, [('total_mul', 'Multiplication'), ('total_add', 'Addition')],
             'Executed operations', 'Timesteps / maximum history length', [r['timesteps'] for r in workloads])
        bars(axes[1], workloads, dram, 'DRAM transfer (MB)', 'Timesteps / maximum history length',
             [r['timesteps'] for r in workloads], dram_scales, stacked=True)
        save(fig, '14_timestep_history_workload', 'Workload/history length and compute/memory cost',
             fixed(timesteps=None)+'\nHistory grows causally from 1 to T in each measured inference.', workloads)
    # Các plot bổ sung giúp phân biệt lợi ích WS và trường hợp thiếu local.
    ws = selected(('ws_local1', 'ws_local4', 'ws', 'ws_local16', 'ws_local32', 'ws_local64'))
    if enough('15_ws_local_capacity', ws):
        fig, axes = plt.subplots(1, 2, figsize=(13, 6.3))
        labels = [r['local_buffer_kb'] for r in ws]
        bars(axes[0], ws, dram, 'DRAM transfer (MB)', 'Local buffer capacity (KiB)', labels, dram_scales, stacked=True)
        bars(axes[1], ws, [('weight_reuse_count', 'Weight tile reuse')], 'Reuse events', 'Local buffer capacity (KiB)', labels)
        save(fig, '15_ws_local_capacity', 'WS local capacity, residency and DRAM traffic',
             fixed(dataflow='WS', local_buffer_kb=None), ws)
    equal_local = selected(('baseline_local64', 'is_local64', 'ws_local64', 'os_local64'))
    if enough('16_dataflow_equal_local64', equal_local):
        fig, ax = plt.subplots(figsize=(10.8, 6.3))
        bars(ax, equal_local, dram, 'DRAM transfer (MB)', 'Dataflow, equal 64 KiB local',
             [r['dataflow'] for r in equal_local], dram_scales)
        save(fig, '16_dataflow_equal_local64', 'Equal-resource dataflow comparison',
             fixed(dataflow=None, local_buffer_kb=64), equal_local)
    spill = selected(('is_spill1', 'is_spill2'))
    if enough('17_is_spill', spill):
        fig, axes = plt.subplots(1, 2, figsize=(13, 6.3))
        bars(axes[0], spill, [('partial_sum_spill_count', 'Spill'), ('partial_sum_reload_count', 'Reload')],
             'Transfer calls', 'Local capacity (KiB)', [r['local_buffer_kb'] for r in spill])
        bars(axes[1], spill, [('partial_sum_read_bytes', 'Partial sum read'),
                             ('partial_sum_write_bytes', 'Partial sum write')],
             'Bytes', 'Local capacity (KiB)', [r['local_buffer_kb'] for r in spill])
        save(fig, '17_is_spill', 'IS partial sum spill/reload under local pressure',
             fixed(dataflow='IS', tile_m=32, tile_k=16, local_buffer_kb=None), spill)
    combined = selected(('baseline', 'combined_is', 'combined_ws', 'combined_os'))
    if enough('18_combined_tradeoffs', combined):
        fig, axes = plt.subplots(1, 2, figsize=(13, 6.3))
        bars(axes[0], combined, dram, 'DRAM transfer (MB)', 'Combined configuration', scales=dram_scales, stacked=True)
        bars(axes[1], combined, [('pe_compute_steps', 'Ideal PE issue groups')], 'PE steps', 'Combined configuration')
        save(fig, '18_combined_tradeoffs', 'Combined configurations: traffic and compute tradeoffs',
             f'T={timestep}, shared=4 KiB. Multiple factors vary; see experiment_results.csv for complete resources.', combined)
    shapes = selected(('pe4', 'pe2x8', 'pe8x2'))
    if enough('19_equal_pe_count_shapes', shapes):
        fig, axes = plt.subplots(1, 2, figsize=(13, 6.3))
        labels = [f'{r["pe_rows"]}×{r["pe_cols"]}' for r in shapes]
        bars(axes[0], shapes, [('pe_compute_steps', 'Ideal PE issue groups')], 'PE steps', 'Shape (16 PEs)', labels)
        bars(axes[1], shapes, [('pe_utilization', 'Active / allocated slots')], 'Utilization (%)', 'Shape (16 PEs)', labels,
             {'pe_utilization': .01})
        save(fig, '19_equal_pe_count_shapes', 'Equal PE count, different array shapes', fixed(pe_rows=None, pe_cols=None), shapes)
    save_studies(by_id, args.output, manifest)
    finish(args.output, manifest)


if __name__ == '__main__':
    main()
