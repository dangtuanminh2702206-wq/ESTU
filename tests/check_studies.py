"""Kiểm tra hai nhóm khảo sát bằng thư viện chuẩn, không cần Matplotlib."""
from dataclasses import asdict, replace
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_experiments import CONFIGS
from scripts import studies


def main():
    by_id = {c.config_id: c for c in CONFIGS}
    selected = [asdict(by_id[k]) for k in studies.STUDIES['both']]
    studies.check_conditions(selected)
    assert len({replace(c, config_id='', factor='') for c in CONFIGS}) == len(CONFIGS)
    pe = [by_id[key] for key in studies.PE_IDS]
    assert [(c.pe_rows, c.tile_m) for c in pe] == [
        (width, tile) for width in (8, 16) for tile in (8, 16, 32)]
    assert [by_id[key].local_buffer_kb for key in studies.WS_IDS] == [*range(32, 43), 48, 64]

    # 10 vị trí = 4 tính thật + 3 bỏ qua do 0 + 3 vị trí ở đuôi tile.
    row = dict(config_id='example', pe_active_slots=4, pe_idle_slots=6,
               pe_skipped_zero=3, pe_potential_ops=7)
    assert studies.slot_breakdown(row) == (40, 30, 30)
    assert studies.dram_mb(dict(dram_read_bytes=900_000, dram_write_bytes=350_000)) == 1.25
    for check, data in ((studies.slot_breakdown, dict(row, pe_skipped_zero=7)),
                        (studies.check_conditions, [dict(selected[0], tile_k=16)]),
                        (studies.check_conditions, [dict(selected[-1], timesteps=10)])):
        try:
            check(data)
        except ValueError:
            continue
        raise AssertionError(f'Accepted inconsistent measurement: {data}')
    print('PASS PE x tile and WS groups, slot accounting, traffic and invalid inputs.')


if __name__ == '__main__':
    main()
