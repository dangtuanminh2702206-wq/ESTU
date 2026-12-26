"""Danh sách các điểm đo dùng chung cho lệnh chạy và biểu đồ."""

PE_WIDTHS = (8, 16)
TILE_M = (8, 16, 32)
WS_CAPACITIES = (*range(32, 43), 48, 64)


def pe_tile_id(width, tile_m):
    # M=8 đã nằm trong nhóm khảo sát kích thước PE.
    return f'pe{width}' if tile_m == 8 else f'pe{width}_m{tile_m}'


PE_IDS = tuple(pe_tile_id(n, m) for n in PE_WIDTHS for m in TILE_M)
WS_IDS = tuple(f'ws_local{kb}' for kb in WS_CAPACITIES)
# A → B: tăng M. B → C: đổi dataflow. C → D: tăng K.
# Các điểm dùng chung PE 16×16, 1 lane, H=32, cache 4 KiB và local buffer 64 KiB.
CONTROLLED = {
    'fixed_a': (8, 32, 'baseline'),
    'fixed_b': (16, 32, 'baseline'),
    'fixed_c': (16, 32, 'ws'),
    'fixed_d': (16, 64, 'ws'),
}
FIXED_IDS = tuple(CONTROLLED)
STUDIES = {'controlled': FIXED_IDS, 'pe-tile': PE_IDS, 'ws-buffer': WS_IDS, 'both': PE_IDS + WS_IDS}


def check_conditions(rows):
    """Không trộn số đo có T, tile, PE hoặc bộ nhớ khác điều kiện khảo sát."""
    fixed = dict(tile_k=32, history_tile=32, buffer_kb=4, timesteps=200,
                 mac_lanes_per_pe=1, and_lanes_per_pe=1)
    for r in rows:
        key = r['config_id']
        width, tile, local = int(r['pe_rows']), int(r['tile_m']), int(r['local_buffer_kb'])
        if key in CONTROLLED:
            expected = (16, 16, 64, 32, 4, 1, 1, 200)
            actual = tuple(int(r[k]) for k in ('pe_rows', 'pe_cols', 'local_buffer_kb',
                           'history_tile', 'buffer_kb', 'mac_lanes_per_pe',
                           'and_lanes_per_pe', 'timesteps'))
            if actual != expected or (tile, int(r['tile_k']), r['dataflow'].lower()) != CONTROLLED[key]:
                raise ValueError(f'Unexpected controlled configuration: {key}')
            continue
        if key in PE_IDS:
            valid = (r['dataflow'].lower() == 'baseline' and local == 8
                     and width in PE_WIDTHS and tile in TILE_M and key == pe_tile_id(width, tile))
        else:
            valid = (r['dataflow'].lower() == 'ws' and width == 1 and tile == 8
                     and local in WS_CAPACITIES and key == f'ws_local{local}')
        if not valid or int(r['pe_cols']) != width or any(int(r[k]) != v for k, v in fixed.items()):
            raise ValueError(f'Unexpected study configuration: {key}')


def slot_breakdown(row):
    """Tách ba nhóm vị trí loại trừ nhau. Dùng được với cả số và chuỗi CSV."""
    active = int(row['pe_active_slots'])
    skipped = int(row['pe_skipped_zero'])
    unused = int(row['pe_idle_slots']) - skipped
    valid = int(row['pe_potential_ops'])
    total = active + skipped + unused
    if min(active, skipped, unused) < 0 or valid != active + skipped or total == 0:
        raise ValueError(f"Inconsistent PE slot counts: {row['config_id']}")
    return tuple(100 * count / total for count in (active, skipped, unused))


def dram_mb(row):
    return (int(row['dram_read_bytes']) + int(row['dram_write_bytes'])) / 1_000_000


def study_report(by_id):
    """Chỉ đưa vào báo cáo các nhóm đã đo đủ, không suy diễn cho --quick hoặc --only."""
    lines = []
    if all(key in by_id for key in PE_IDS):
        lines += ['', '## Kích thước tile và mức sử dụng PE', '',
                  'Giữ K = H = 32, cache chung 4 KiB và bộ đệm cục bộ 8 KiB. '
                  'Ba tỷ lệ cùng dùng mẫu số là tổng số vị trí PE trong lịch tính.', '',
                  '| PE | M | Hoạt động | Bỏ qua do 0 | Trống do kích thước | Bước PE |',
                  '|---|---:|---:|---:|---:|---:|']
        for key in PE_IDS:
            r = by_id[key]
            active, zero, tail = slot_breakdown(r)
            lines.append(f"| {r['pe_rows']}×{r['pe_cols']} | {r['tile_m']} | {active:.2f}% | "
                         f"{zero:.2f}% | {tail:.2f}% | {r['pe_compute_steps']} |")
        lines += ['', '![Tile và PE](plots/20_pe_tile_utilization.png)']
    if all(key in by_id for key in WS_IDS):
        group = [by_id[key] for key in WS_IDS]
        first = next((r for r in group if int(r['weight_reuse_count']) > 0), None)
        best = min(group, key=dram_mb)
        lines += ['', '## Dung lượng cục bộ của Weight Stationary', '',
                  'Giữ PE 1×1, M = 8, K = H = 32 và cache chung 4 KiB.']
        if first:
            lines += ['', f"Mức nhỏ nhất có tái sử dụng trong các điểm đã đo là "
                      f"**{first['local_buffer_kb']} KiB**."]
        lines += ['', f"Dung lượng nhỏ nhất đạt lưu lượng thấp nhất trong nhóm là "
                  f"**{best['local_buffer_kb']} KiB** với {dram_mb(best):.6f} MB đọc và ghi.",
                  '', '![Bộ đệm WS](plots/21_ws_buffer_threshold.png)']
    if all(key in by_id for key in FIXED_IDS):
        group = [by_id[key] for key in FIXED_IDS]
        check_conditions(group)
        lines += ['', '## So sánh A–D trên cùng phần cứng mô phỏng', '',
                  'PE 16×16, 1 lane, H = 32, cache 4 KiB, local buffer 64 KiB, 200 timestep. '
                  'A và B thay M. B và C thay dataflow. C và D thay K.', '',
                  '| Điểm | Dataflow | M | K | Load | Compute | Store | Đọc MB | Ghi MB | Bước PE | PE utilization |',
                  '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for name, r in zip('ABCD', group):
            lines.append(f"| {name} | {r['dataflow']} | {r['tile_m']} | {r['tile_k']} | "
                         f"{r['load_calls']} | {r['compute_tile_calls']} | {r['write_calls']} | "
                         f"{int(r['dram_read_bytes'])/1e6:.6f} | {int(r['dram_write_bytes'])/1e6:.6f} | "
                         f"{r['pe_compute_steps']} | {float(r['pe_utilization']):.2%} |")
        lines += ['', '![DRAM và PE](plots/22_controlled_dram_steps.png)',
                  '', '![Lượt gọi và utilization](plots/23_controlled_calls_utilization.png)']
    return lines
