"""Xuất checkpoint và encoded input của ESTU thành bộ binary cho C model."""
import argparse
from math import isfinite, sqrt
from pathlib import Path
import sys

from model_files import LAYERS, ROOT


def fold_quantize(net, weight_prefix, bn_prefix, np, torch):
    """Giữ thứ tự tính của notebook: BN fold -> lượng tử -> nhân lại scale."""
    weights = net[weight_prefix+'.weight'].clone().squeeze()
    gain = net[bn_prefix+'.weight']
    variance = net[bn_prefix+'.running_var']
    for row in range(weights.shape[0]):
        weights[row] = weights[row] * gain[row] / sqrt(1e-5 + variance[row])
    maximum = max(weights.max().item(), -weights.min().item())
    if not isfinite(maximum) or maximum <= 0:
        raise ValueError(f'{weight_prefix}: invalid weight range')
    scale = 127 / maximum
    quantized_float = (weights * scale).round() / scale
    encoded = np.clip(np.round(quantized_float.cpu().numpy() * scale), -128, 127)
    return encoded.astype(np.int8), scale


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', required=True, type=Path,
                        help='Main_ESTU/scripts/Python, chứa thư mục content/')
    parser.add_argument('--out', type=Path, default=ROOT/'build/exported_data')
    args = parser.parse_args()
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error('Choose a new or empty --out directory to preserve existing files.')
    content = args.source_dir/'content'
    checkpoint = content/'T400_M200residual.pth'
    encoded_input = content/'embedding_in_T_B_N_C.npy'
    for file in (checkpoint, encoded_input):
        if not file.is_file():
            parser.error(f'Missing source: {file}')
    try:
        import numpy as np
        import torch
    except ImportError as error:
        parser.error(f'Export requires NumPy and PyTorch: {error}')
    # Nguồn checkpoint chính thức đã biết. Không dùng checkpoint không rõ nguồn.
    net = torch.load(checkpoint, map_location='cpu', weights_only=True)['net']
    matrices, scales = {}, []
    for name, rows, columns, weight_prefix, bn_prefix, reverse in LAYERS:
        matrix, scale = fold_quantize(net, weight_prefix, bn_prefix, np, torch)
        if matrix.shape != (rows, columns):
            raise ValueError(f'{name}: shape {matrix.shape}, expected {(rows, columns)}')
        # Theo notebook: đảo cột O, MLP1, MLP2, Class, không đảo các lớp khác.
        if reverse:
            matrix = matrix[:, ::-1].copy()
        matrices[name] = matrix
        scales.append(scale)
    spikes = np.squeeze(np.load(encoded_input, allow_pickle=False))
    if spikes.ndim != 2 or spikes.shape[0] < 200 or spikes.shape[1] != 32:
        raise ValueError(f'Encoded input must contain at least 200x32 values: {spikes.shape}')
    spikes = spikes[:200]
    if not np.all((spikes == 0) | (spikes == 1)):
        raise ValueError('Encoded input must contain only 0 or 1')
    args.out.mkdir(parents=True, exist_ok=True)
    for name, matrix in matrices.items():
        matrix.tofile(args.out/f'weights_{name}.bin')
        print(f'weights_{name}.bin: {matrix.shape}, {matrix.size} bytes')
    np.asarray(scales, dtype='<f4').tofile(args.out/'layer_scales.bin')
    spikes.astype(np.uint8).tofile(args.out/'input_spikes.bin')
    print(f'Exported to {args.out.resolve()}')


if __name__ == '__main__':
    main()
