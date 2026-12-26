import csv
import hashlib
import struct
from ctypes import c_int16, c_int32
from itertools import zip_longest

if not __debug__:
    raise SystemExit("Verification requires assertions. Disable -O and PYTHONOPTIMIZE.")

GOLDEN_SHA256 = 'a6c906a18778322e1d8d5223ced13e14ab3fb164734bdfbaf155ab1615c72315'


def integrate(current, previous, beta, threshold, width):
    """Tái hiện integrate()/integrate2() cho một vector tại một timestep."""
    integer = c_int16 if width == 16 else c_int32
    potential = []
    spikes = []
    for current_value, old_value in zip(current, previous, strict=True):
        x = integer(current_value).value
        old = integer(old_value).value
        fixed = c_int32((old << 12) + (x * beta << 6) - old * beta).value
        magnitude = abs(fixed) >> 12
        voltage = integer(-magnitude if fixed < 0 else magnitude).value
        spike = int(threshold > 0 and voltage >= threshold)
        spikes.append(spike)
        potential.append(0 if spike else voltage)
    return spikes, potential


def forward(inputs, weights, coefficients):
    """Mô hình tensor theo notebook. Mỗi yield cung cấp output và state sau reset."""
    states = {}
    keys = [[] for _ in range(4)]
    values = [[] for _ in range(4)]
    for t, sample in enumerate(inputs):
        tensors = {}
        potentials = {}

        def lif(op, currents):
            # Một state 16 phần tử được dùng lần lượt bởi 4 attention head.
            state_key = 16 if 16 <= op <= 19 else op
            state = states.get(state_key, [0] * len(currents))
            beta, threshold = coefficients[op]
            tensors[op], states[state_key] = integrate(
                currents, state, beta, threshold, 32 if op == 25 else 16)
            potentials[op] = states[state_key]

        def dense(op, vector):
            # Tích vô hướng đầy đủ, kể cả khi x bằng 0.
            lif(op, [sum(x * w for x, w in zip(vector, row, strict=True))
                     for row in weights[op]])

        def residual(op, first, second):
            tensors[op] = [a + b for a, b in zip(tensors[first], tensors[second], strict=True)]

        dense(0, sample)
        dense(1, tensors[0])
        residual(2, 0, 1)
        dense(3, tensors[2])
        for head in range(4):
            dense(4 + head, tensors[2])
            keys[head].append(tensors[4 + head])
        for head in range(4):
            query = tensors[3][head * 16:(head + 1) * 16]
            tensors[8 + head] = [sum(q * k for q, k in zip(query, key, strict=True))
                                 for key in keys[head]]
        for head in range(4):
            dense(12 + head, tensors[2])
            values[head].append(tensors[12 + head])
        for head in range(4):
            scores = tensors[8 + head]
            currents = [sum(score * val for score, val in zip(scores, column, strict=True))
                        for column in zip(*values[head], strict=True)]
            lif(16 + head, currents)
        dense(20, [bit for op in range(16, 20) for bit in tensors[op]])
        residual(21, 2, 20)
        dense(22, tensors[21])
        dense(23, tensors[22])
        residual(24, 21, 23)
        dense(25, tensors[24])
        yield t, tensors, potentials


def fixtures(data):
    mapping = {'emb_proj': [0], 'emb_rpe': [1], 'Q': [3], 'K': list(range(4, 8)),
               'V': list(range(12, 16)), 'O': [20], 'MLP1': [22], 'MLP2': [23], 'class': [25]}
    widths = {'emb_proj': 32, 'MLP2': 128}
    scales = struct.unpack('<9f', (data/'layer_scales.bin').read_bytes())
    weights, coefficients = {}, {}
    for layer, (name, ops) in enumerate(mapping.items()):
        raw = (data/f'weights_{name}.bin').read_bytes()
        signed = [x if x < 128 else x-256 for x in raw]
        columns = widths.get(name, 64)
        rows = [signed[i:i+columns] for i in range(0, len(signed), columns)]
        for index, op in enumerate(ops):
            weights[op] = rows[index*16:(index+1)*16] if len(ops) == 4 else rows
            threshold = int(scales[layer] * (4 if layer == 8 else 64) + .5)
            coefficients[op] = 2048, threshold
    coefficients.update({op: (2048, 64) for op in range(16, 20)})
    raw = (data/'input_spikes.bin').read_bytes()
    inputs = [list(raw[t*32:(t+1)*32]) for t in range(200)]
    return inputs, weights, coefficients


def expected_records(data, golden):
    """Mỗi output kỳ vọng được kiểm tra với upstream trước khi so checkpoint C."""
    if hashlib.sha256(golden.read_bytes()).hexdigest() != GOLDEN_SHA256:
        raise ValueError("Unexpected golden_official.csv checksum. Restore the original fixture.")
    with golden.open(newline='') as file:
        official = csv.reader(file)
        header = next(official)
        for t, tensors, potentials in forward(*fixtures(data)):
            for op in range(26):
                head = next((op - start for start in (4, 8, 12, 16)
                             if start <= op < start + 4), -1)
                length = t + 1 if 8 <= op <= 11 else 1
                dtype = 'INT' if op in (2, 21, 24) or 8 <= op <= 11 else 'SPIKE'
                for i, value in enumerate(tensors[op]):
                    row = list(map(str, [t, op, 'output', head, i, length, dtype, value]))
                    upstream = next(official, None)
                    if row != upstream:
                        raise AssertionError(f'Independent Python / upstream mismatch: {row}, {upstream}')
                    yield row
                for i, value in enumerate(potentials.get(op, [])):
                    yield list(map(str, [t, op, 'potential', head, i, length, 'INT', value]))
        if next(official, None) is not None:
            raise AssertionError('Official golden has extra rows.')
        assert header == ['t','op','kind','head','index','valid_length','dtype','value']


def compare_checkpoint(actual, data, golden):
    counts = {'output': 0, 'potential': 0}
    mismatch = 0
    first = None
    with actual.open(newline='') as file:
        rows = csv.reader(file)
        assert next(rows) == ['t','op','kind','head','index','valid_length','dtype','value']
        for expected, observed in zip_longest(expected_records(data, golden), rows):
            if expected is None or observed is None or expected[:-1] != observed[:-1]:
                raise AssertionError(f'Checkpoint key mismatch: {expected}, {observed}')
            counts[expected[2]] += 1
            if expected[-1] != observed[-1]:
                mismatch += 1
                if first is None:
                    first = dict(zip(['t','op','kind','head','index','valid_length','dtype','expected'],
                                     expected, strict=True))
                    first['actual'] = observed[-1]
    return counts, mismatch, first
