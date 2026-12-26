"""Chuyển binary thực tế sang text; không cần NumPy/PyTorch."""
import argparse
import csv
from math import floor, isfinite
from pathlib import Path
import struct
import sys

from model_files import LAYERS, ROOT


def load_exact(path, size):
    content = path.read_bytes()
    if len(content) != size:
        raise ValueError(f'{path}: {len(content)} bytes, expected {size}')
    return content


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT/'data')
    parser.add_argument('--out', type=Path, default=ROOT/'readable_txt')
    parser.add_argument('--golden', type=Path, default=ROOT/'tests/data/golden_official.csv',
                        help='Golden của fixture gốc, không phải kết quả chạy C hiện tại')
    args = parser.parse_args()
    scales = struct.unpack('<9f', load_exact(args.data/'layer_scales.bin', 36))
    if not all(isfinite(scale) and scale > 0 for scale in scales):
        raise ValueError('Layer scales must be finite and positive')
    matrices = {}
    for name, rows, columns, *_ in LAYERS:
        size = rows*columns
        matrices[name] = struct.unpack(f'{size}b', load_exact(args.data/f'weights_{name}.bin', size))
    spikes = load_exact(args.data/'input_spikes.bin', 6400)
    if any(spike > 1 for spike in spikes):
        raise ValueError('Input must contain only 0 or 1')
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows, columns, *_ in LAYERS:
        with (args.out/f'weight_{name}.txt').open('w', encoding='utf-8') as file:
            file.write(f'Ma tran: {rows} hang x {columns} cot; int8 [output][input]\n')
            values = matrices[name]
            for row in range(rows):
                file.write(' '.join(f'{value:4d}' for value in values[row*columns:(row+1)*columns])+'\n')
    with (args.out/'model_params.txt').open('w', encoding='utf-8') as file:
        file.write('DECAY = 2048/4096 = 0.5; voltage: 6 fractional bits\n')
        for (name, *_), scale in zip(LAYERS, scales, strict=True):
            threshold = floor(scale*(4 if name == 'class' else 64)+0.5)
            file.write(f'{name:8s}: scale={scale:.8f}; integer threshold={threshold}\n')
        file.write('Attention threshold=64; delta=[8,9,7,9,9,6,7,7,7,9,8,7,9,6,8,6]\n')
    with (args.out/'input_spikes.txt').open('w', encoding='utf-8') as file:
        file.write('200 timesteps x 32 channels; mỗi kênh gốc -> cặp positive, negative\n')
        for t in range(200):
            file.write(f'TS {t:03d}: '+''.join(map(str, spikes[t*32:(t+1)*32]))+'\n')
    counts, seen = [0]*13, set()
    with args.golden.open(newline='') as file:
        for record in csv.DictReader(file):
            if record['op'] == '25':
                t, index, value = (int(record[key]) for key in ('t', 'index', 'value'))
                if not 0 <= t < 200 or not 0 <= index < 13 or value not in (0, 1) or (t, index) in seen:
                    raise ValueError('Invalid classifier golden row')
                seen.add((t, index))
                counts[index] += value
    if len(seen) != 2600:
        raise ValueError('Expected 200x13 classifier golden values')
    winner = max(range(13), key=counts.__getitem__)
    with (args.out/'golden_output.txt').open('w', encoding='utf-8') as file:
        file.write(f'Golden fixture gốc: {args.golden.name}\n')
        file.write('Đây là tham chiếu; kết quả chạy C hiện tại nằm trong results/.\n')
        for index, count in enumerate(counts):
            file.write(f'Class {index:2d}: {count} spikes'+(' <<< DU DOAN' if index == winner else '')+'\n')
    print(f'Exported readable files to {args.out.resolve()}')


if __name__ == '__main__':
    main()
