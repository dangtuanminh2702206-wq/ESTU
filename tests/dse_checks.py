"""Oracle DSE độc lập: golden upstream, mapping PE và replay memory trace.

Không dùng counter C để tạo expected arithmetic/PE. Dữ liệu zero được lấy từ input
gốc và output upstream; mapping được tái dựng từ kích thước tensor và config.
"""
from collections import Counter, OrderedDict, defaultdict
import csv
from functools import lru_cache
import gzip
import hashlib
from itertools import takewhile, zip_longest
import json
from pathlib import Path

from execution_checks import DENSE, csv_rows, expected_schedule, verify_reports
from reference import expected_records

ROOT = Path(__file__).resolve().parents[1]
PE_KINDS = {'compute_dense_spike_tile': 'dense_spike',
            'compute_dense_integer_tile': 'dense_integer',
            'compute_qk_tile': 'qk', 'compute_attention_tile': 'attention'}
PE_METRICS = ('pe_compute_steps', 'pe_dispatch_calls', 'pe_active_slots', 'pe_idle_slots',
              'pe_potential_ops', 'pe_reduction_adds', 'pe_skipped_zero',
              'buffer_to_pe_bytes', 'pe_to_buffer_bytes')


def ceildiv(value, size):
    return (value + size - 1) // size


def existing_csv(directory, name):
    path = Path(directory) / name
    return path if path.exists() else Path(str(path) + '.gz')


@lru_cache(maxsize=1)
def upstream_outputs():
    """Đọc output công bố, không lấy output C làm golden cho zero mask."""
    result = defaultdict(list)
    for row in csv_rows(ROOT / 'tests/data/golden_official.csv'):
        if row['kind'] == 'output':
            result[int(row['t']), int(row['op'])].append(int(row['value']))
    return result


def dense_input(t, op):
    outputs = upstream_outputs()
    if op == 0:
        return list((ROOT / 'data/input_spikes.bin').read_bytes()[t*32:(t+1)*32])
    previous = {1: 0, 3: 2, 20: None, 22: 21, 23: 22, 25: 24}
    if op == 20:
        return [value for h in range(4) for value in outputs[t, 16+h]]
    return outputs[t, previous.get(op, 2)]


def compute_tiles(directory, config):
    """Kích thước và offset toán học của mỗi compute dispatch, độc lập PE C."""
    ordinal = Counter()
    tile_id = 0
    M, K, H = (int(config[k]) for k in ('tile_m', 'tile_k', 'history_tile'))
    is_flow = config.get('dataflow', 'baseline').lower() == 'is'
    for row in csv_rows(existing_csv(directory, 'execution_trace.csv')):
        if row['stage'] == 'compute':
            tile_id += 1
        for field in ('config_id','pe_rows','pe_cols'):
            assert row[field] == str(config[field]), ('execution trace config',field)
        assert row['dataflow'].lower() == config['dataflow'].lower()
        assert int(row['mac_lanes']) == config['mac_lanes_per_pe']
        assert int(row['and_lanes']) == config['and_lanes_per_pe']
        assert int(row['tile_index']) == tile_id, ('execution trace compute event index',row)
        name = row['tensor']
        roles = {'Q':'query','QK_scores':'score','K_history':'key_history',
                 'V_history':'value_history','current':'accumulator',
                 'attention_current':'accumulator','-':'compute'}
        role = roles.get(name,'weight' if name.startswith('W_') else
                         'input' if name.startswith('input_') else
                         'state' if name.startswith('potential_') else 'activation')
        assert row['tensor_role'] == role, ('execution trace tensor role',name,row['tensor_role'])
        if row['stage'] != 'compute':
            continue
        fn = row['function']
        if fn not in PE_KINDS:
            continue
        t, op = int(row['t']), int(row['op'])
        index = ordinal[t, op, fn]
        ordinal[t, op, fn] += 1
        if op in DENSE:
            inputs, outputs, _ = DENSE[op]
            groups_o, groups_k = ceildiv(outputs, M), ceildiv(inputs, K)
            go, gk = (index % groups_o, index // groups_o) if is_flow else divmod(index, groups_k)
            first_o, first_k = go*M, gk*K
            rows, reduction = min(M, outputs-first_o), min(K, inputs-first_k)
        elif 8 <= op < 12:
            first_o, first_k = index*H, 0
            rows, reduction = min(H, t+1-first_o), 16
        else:
            groups_o, groups_k = ceildiv(16, M), ceildiv(t+1, H)
            go, gk = (index % groups_o, index // groups_o) if is_flow else divmod(index, groups_k)
            first_o, first_k = go*M, gk*H
            rows, reduction = min(M, 16-first_o), min(H, t+1-first_k)
        assert rows > 0 and reduction > 0, ('extra compute tile', t, op, index)
        yield {'tile': tile_id, 't': t, 'op': op, 'head': int(row['head']),
               'kind': PE_KINDS[fn], 'rows': rows, 'reduction': reduction,
               'first_o': first_o, 'first_k': first_k}


def expected_pe_dispatch(tile, config):
    """Tái dựng từng nhóm output và reduction lane bằng Python.

    active là phép toán được thực hiện; idle gồm tail và slot bỏ vì zero.
    reduction_adds mô tả các phép cộng trong mapping, không cộng lần hai vào ALU ESTU.
    """
    rows, reduction, kind = tile['rows'], tile['reduction'], tile['kind']
    R, C = int(config['pe_rows']), int(config['pe_cols'])
    L = int(config['and_lanes_per_pe'] if kind == 'qk' else config['mac_lanes_per_pe'])
    width = C*L
    active, reduction_adds = 0, 0
    vector = dense_input(tile['t'], tile['op']) if kind == 'dense_spike' else None
    for first_o in range(0, rows, R):
        for first_k in range(0, reduction, width):
            for out in range(first_o, min(rows, first_o+R)):
                nonzero = 0
                for k in range(first_k, min(reduction, first_k+width)):
                    if kind == 'dense_spike':
                        keep = vector[tile['first_k']+k] != 0
                    elif kind == 'attention':
                        keep = upstream_outputs()[tile['first_k']+k, tile['op']-4][tile['first_o']+out] != 0
                    else:
                        keep = True
                    nonzero += keep
                active += nonzero
                reduction_adds += max(0, nonzero-1)
    steps = ceildiv(rows, R)*ceildiv(reduction, width)
    potential = rows*reduction
    b2pe = potential*(3 if kind == 'dense_integer' else 2) + (0 if kind == 'qk' else rows*4)
    pe2b = rows*(1 if kind == 'qk' else 4)
    return {'pe_compute_steps': steps, 'pe_dispatch_calls': 1, 'pe_active_slots': active,
            'pe_idle_slots': steps*R*C*L-active, 'pe_potential_ops': potential,
            'pe_skipped_zero': potential-active, 'pe_reduction_adds': reduction_adds,
            'buffer_to_pe_bytes': b2pe, 'pe_to_buffer_bytes': pe2b,
            'local_read_bytes': b2pe, 'local_write_bytes': pe2b, 'lanes': L}


def verify_pe_trace(directory, summary):
    totals = defaultdict(Counter)
    names = {'steps': 'pe_compute_steps', 'active_slots': 'pe_active_slots',
             'idle_slots': 'pe_idle_slots', 'potential_ops': 'pe_potential_ops',
             'skipped_zero': 'pe_skipped_zero', 'reduction_adds': 'pe_reduction_adds',
             'buffer_to_pe_bytes': 'buffer_to_pe_bytes', 'pe_to_buffer_bytes': 'pe_to_buffer_bytes',
             'local_read_bytes': 'local_read_bytes', 'local_write_bytes': 'local_write_bytes'}
    count = 0
    for tile, row in zip_longest(compute_tiles(directory, summary),
                                 csv_rows(existing_csv(directory, 'pe_trace.csv'))):
        assert tile is not None and row is not None, 'PE trace dispatch count'
        count += 1
        for key in ('t', 'op', 'head', 'tile'):
            assert int(row[key]) == tile[key], ('PE dispatch key', key, row, tile)
        assert row['kind'] == tile['kind']
        assert int(row['output_start']) == int(row['reduction_start']) == 0
        assert int(row['output_count']) == tile['rows']
        assert int(row['reduction_count']) == tile['reduction']
        assert row['dataflow'].lower() == summary['dataflow'].lower()
        assert row['config_id'] == summary['config_id']
        for key in ('pe_rows', 'pe_cols'):
            assert int(row[key]) == int(summary[key])
        expected = expected_pe_dispatch(tile, summary)
        assert int(row['lanes']) == expected['lanes']
        for field, metric in names.items():
            assert int(row[field]) == expected[metric], ('independent PE replay', tile, field,
                                                        row[field], expected[metric])
        for key in PE_METRICS:
            totals[tile['op']][key] += expected[key]
        totals[tile['op']]['pe_local_read'] += expected['local_read_bytes']
        totals[tile['op']]['pe_local_write'] += expected['local_write_bytes']
    ops = {int(r['op']): r for r in csv_rows(Path(directory)/'op_stats.csv')}
    for op in range(26):
        for key in PE_METRICS:
            assert int(ops[op][key]) == totals[op][key], ('PE op total', op, key)
        # Load ghi local; store đọc local. Không cộng block + element:
        # logical_*_bytes chỉ mô tả một lần cho mỗi transfer.
        assert int(ops[op]['local_buffer_read_bytes']) == int(ops[op]['logical_write_bytes'])+totals[op]['pe_local_read']
        assert int(ops[op]['local_buffer_write_bytes']) == int(ops[op]['logical_read_bytes'])+totals[op]['pe_local_write']
        if op in DENSE:
            inputs, outputs, _ = DENSE[op]
            assert totals[op]['pe_potential_ops'] == inputs*outputs*summary['timesteps']
        elif 8 <= op < 12 or 16 <= op < 20:
            assert totals[op]['pe_potential_ops'] == 16*summary['timesteps']*(summary['timesteps']+1)//2
        if op in DENSE or 16 <= op < 20:
            assert totals[op]['pe_skipped_zero'] == int(ops[op]['skipped_zero'])
        active = totals[op]['pe_active_slots']
        expected_mul = active if (op in DENSE and not DENSE[op][2]) or 16 <= op < 20 else 0
        expected_add = 64*summary['timesteps'] if op in (2,21,24) else active
        expected_and = active if 8 <= op < 12 else 0
        assert int(ops[op]['kernel_mul']) == expected_mul, ('independent multiply count',op)
        assert int(ops[op]['kernel_add']) == expected_add, ('independent add count',op)
        assert int(ops[op]['kernel_and']) == expected_and, ('independent AND count',op)
        popcount = summary['timesteps']*(summary['timesteps']+1)//2 if 8 <= op < 12 else 0
        assert int(ops[op]['logical_popcount16']) == popcount
        decoder_add = sum(sum(upstream_outputs()[t,25]) for t in range(summary['timesteps'])) if op == 25 else 0
        assert int(ops[op]['decoder_add']) == decoder_add
        assert int(ops[op]['local_buffer_peak_bytes']) <= summary['local_buffer_bytes']
    for key in PE_METRICS:
        assert summary[key] == sum(row[key] for row in totals.values()), ('PE summary', key)
    assert count == summary['pe_trace_rows']
    potential = summary['pe_active_slots']+summary['pe_idle_slots']
    expected_utilization = summary['pe_active_slots']/potential if potential else 0.0
    assert abs(summary['pe_utilization']-expected_utilization) < 1e-8
    return count


def verify_golden(directory, timesteps):
    actual = csv_rows(existing_csv(directory, 'checkpoints.csv'))
    expected = takewhile(lambda r:int(r[0]) < timesteps,
                         expected_records(ROOT/'data', ROOT/'tests/data/golden_official.csv'))
    counts = Counter()
    keys = ('t', 'op', 'kind', 'head', 'index', 'valid_length', 'dtype', 'value')
    for left, right in zip_longest(expected, actual):
        observed = [right[k] for k in keys] if right is not None else None
        assert left == observed, ('golden checkpoint', left, observed)
        counts[left[2]] += 1
    return dict(counts)


class ScheduleOracle:
    """Mô hình lịch theo kích thước mạng, dùng OrderedDict thay linked-list C.

    Cache weight chỉ chứa payload int8 readonly. Working storage được đặt lại ở
    từng phase; LRU phải nhường chỗ cho phase đó trước khi lookup weight mới.
    """
    def __init__(self, config):
        self.config = config
        self.M, self.K, self.H = (int(config[k]) for k in ('tile_m', 'tile_k', 'history_tile'))
        self.capacity = int(config['local_buffer_bytes'])
        self.flow = config.get('dataflow', 'baseline').lower()
        self.weights, self.resident, self.working = OrderedDict(), 0, 0
        self.t, self.op, self.tile = 0, 0, 0
        self.data, self.arch = defaultdict(Counter), defaultdict(Counter)
        self.events = []
        self.run()

    def event(self, event, role, rows, cols, size, key=None):
        tensor, offset, stride = '-', 0, 0
        if key is not None:
            op, row, k, _, _, inputs = key
            names = {0:'W_emb_proj',1:'W_emb_rpe',3:'W_query',20:'W_out',
                     22:'W_mlp1',23:'W_mlp2',25:'W_class'}
            tensor = names.get(op, 'W_key' if 4 <= op < 8 else 'W_value')
            head = op-4 if 4 <= op < 8 else op-12 if 12 <= op < 16 else 0
            offset, stride = (head*16+row)*inputs+k, inputs
        head = next((self.op-start for start in (4,8,12,16) if start <= self.op < start+4),-1)
        self.events.append((self.t,self.op,head,self.flow,event,role,self.tile,rows,cols,size,
                            self.resident,self.working,self.capacity,self.config['config_id'],
                            tensor,offset,stride))

    def evict(self, incoming=0):
        while self.weights and self.resident+self.working+incoming > self.capacity:
            key, size = self.weights.popitem(last=False)
            self.resident -= size
            self.event('evict','weight',key[3],key[4],size,key)

    def scratch(self, size):
        self.working = size
        self.evict()
        a = self.arch[self.op]
        a['local_buffer_peak_bytes'] = max(a['local_buffer_peak_bytes'],self.resident+size)
        a['allocated_storage_bytes'] = self.capacity
        assert self.resident+size <= self.capacity, ('oracle local capacity',self.op,size)

    def transfer(self, elements, width=1, write=False):
        d = self.data[self.op]
        d['stores' if write else 'loads'] += 1
        d['write_elements' if write else 'read_elements'] += elements
        d['write_bytes' if write else 'read_bytes'] += elements*width

    def compute(self):
        self.tile += 1

    def reuse(self, role, rows, cols, size):
        self.arch[self.op]['input_reuse_count'] += 1
        self.event('reuse',role,rows,cols,size)

    def psum(self, reload, rows):
        a = self.arch[self.op]
        a['partial_sum_reload_count' if reload else 'partial_sum_spill_count'] += 1
        a['partial_sum_read_bytes' if reload else 'partial_sum_write_bytes'] += rows*4
        self.event('reload' if reload else 'spill','psum',1,rows,rows*4)

    def weight(self, row, k, rows, count, inputs, active):
        size = rows*count
        if self.flow != 'ws':
            self.scratch(active+size)
            self.transfer(size)
            return
        self.scratch(active)
        key = self.op,row,k,rows,count,inputs
        if key in self.weights:
            self.weights.move_to_end(key)
            self.arch[self.op]['weight_reuse_count'] += 1
            self.event('reuse','weight',rows,count,size,key)
            return
        self.evict(size)
        self.weights[key] = size
        self.resident += size
        self.transfer(size)
        self.scratch(active)
        self.event('retain','weight',rows,count,size,key)

    def lif(self, neurons):
        state_width = 4 if self.op == 25 else 2
        for first in range(0,neurons,self.M):
            n = min(self.M,neurons-first)
            self.transfer(n,4); self.transfer(n,state_width)
            self.scratch(n*(5+state_width))
            self.compute()
            self.transfer(n,state_width,True); self.transfer(n,1,True)

    def dense(self):
        inputs,outputs,spike = DENSE[self.op]
        width = 1 if spike else 2
        if self.flow == 'is':
            max_stage = min(self.K,inputs)*(width+min(self.M,outputs))
            retain = max_stage+outputs*4 <= self.capacity
            self.event('retain_all' if retain else 'spill_schedule','psum',1,outputs,outputs*4)
            acc = (outputs if retain else min(self.M,outputs))*4
            for k in range(0,inputs,self.K):
                count = min(self.K,inputs-k)
                self.scratch(count*(width+min(self.M,outputs))+acc)
                self.transfer(count,width)
                for row in range(0,outputs,self.M):
                    rows = min(self.M,outputs-row)
                    self.scratch(count*(width+rows)+acc)
                    if row: self.reuse('input',1,count,count*width)
                    if not retain and k:
                        self.transfer(rows,4); self.psum(True,rows)
                    self.transfer(rows*count)
                    self.compute()
                    if not retain or k+count == inputs:
                        self.transfer(rows,4,True)
                        if k+count < inputs: self.psum(False,rows)
        else:
            for row in range(0,outputs,self.M):
                rows = min(self.M,outputs-row)
                for k in range(0,inputs,self.K):
                    count = min(self.K,inputs-k)
                    active = count*width+rows*4
                    self.scratch(active+(0 if self.flow == 'ws' else rows*count))
                    self.transfer(count,width)
                    self.weight(row,k,rows,count,inputs,active)
                    self.compute()
                self.transfer(rows,4,True)
        self.lif(outputs)
        if self.op == 25:
            self.transfer(13)
            self.compute()

    def qk(self):
        length = self.t+1
        keep = self.flow in ('baseline','is')
        self.scratch(16+min(self.H,length)*17)
        if keep: self.transfer(16)
        for first in range(0,length,self.H):
            n = min(self.H,length-first)
            self.scratch(16+n*17)
            if not keep: self.transfer(16)
            elif first: self.reuse('query',1,16,16)
            self.transfer(n*16)
            if self.flow == 'ws': self.event('ephemeral','keys',n,16,n*16)
            self.compute()
            self.transfer(n,1,True)

    def attention(self):
        length, dmax = self.t+1, min(self.M,16)
        if self.flow == 'is':
            retain = min(self.H,length)*(dmax+1)+64 <= self.capacity
            self.event('retain_all' if retain else 'spill_schedule','psum',1,16,64)
            acc = (16 if retain else dmax)*4
            for first in range(0,length,self.H):
                n = min(self.H,length-first)
                self.scratch(n*(dmax+1)+acc)
                self.transfer(n)
                for d in range(0,16,self.M):
                    dims = min(self.M,16-d)
                    self.scratch(n*(dims+1)+acc)
                    if d: self.reuse('score',1,n,n)
                    if not retain and first:
                        self.transfer(dims,4); self.psum(True,dims)
                    self.transfer(n*dims)
                    self.compute()
                    if not retain or first+n == length:
                        self.transfer(dims,4,True)
                        if first+n < length: self.psum(False,dims)
        else:
            for d in range(0,16,self.M):
                dims = min(self.M,16-d)
                for first in range(0,length,self.H):
                    n = min(self.H,length-first)
                    self.scratch(n*(dims+1)+dims*4)
                    self.transfer(n); self.transfer(n*dims)
                    if self.flow == 'ws': self.event('ephemeral','values',n,dims,n*dims)
                    self.compute()
                self.transfer(dims,4,True)
        self.lif(16)

    def run(self):
        for self.t in range(int(self.config['timesteps'])):
            for self.op in range(26):
                if self.op in DENSE: self.dense()
                elif 8 <= self.op < 12: self.qk()
                elif 16 <= self.op < 20: self.attention()
                else:
                    width = 1 if self.op == 2 else 2
                    for first in range(0,64,self.M):
                        n = min(self.M,64-first)
                        self.transfer(n,width); self.transfer(n)
                        self.scratch(n*(width+3))
                        self.compute()
                        self.transfer(n,2,True)


@lru_cache(maxsize=1)
def cached_schedule(config_json):
    return ScheduleOracle(json.loads(config_json))


def schedule_oracle(config):
    return cached_schedule(json.dumps(config,sort_keys=True))


def expected_dse_schedule(config):
    calls,_ = expected_schedule(config)
    if 'local_buffer_bytes' not in config:
        return expected_schedule(config)
    oracle = schedule_oracle(config)
    data = {}
    for op,d in oracle.data.items():
        values = tuple(d[k] for k in ('loads','stores','read_elements','write_elements','read_bytes','write_bytes'))
        data[op] = values
        for fn,key in (('estu_load_tensor','loads'),('estu_store_tensor','stores'),
                       ('read_element','read_elements'),('write_element','write_elements')):
            calls[op,fn] = d[key]
    if config.get('dataflow','baseline').lower() == 'baseline':
        legacy_calls,legacy_data = expected_schedule(config)
        assert calls == legacy_calls and data == legacy_data, 'baseline oracle disagreement'
    return calls,data


def verify_dataflow_trace(directory, summary):
    oracle = schedule_oracle(summary)
    fields = ('t','op','head','dataflow','event','role','tile_index','rows','cols','bytes',
              'resident_bytes','working_bytes','local_capacity_bytes','config_id',
              'tensor','offset_bytes','stride_bytes')
    text_fields = {'dataflow','event','role','config_id','tensor'}
    count = 0
    for expected,row in zip_longest(oracle.events,csv_rows(existing_csv(directory,'dataflow_trace.csv'))):
        assert expected is not None and row is not None, 'dataflow event count'
        actual = tuple(row[key].lower() if key == 'dataflow' else row[key] if key in text_fields
                       else int(row[key]) for key in fields)
        assert expected == actual, ('independent local LRU / dataflow replay', expected, actual)
        count += 1
    assert count == summary['dataflow_trace_rows']
    ops = {int(r['op']):r for r in csv_rows(Path(directory)/'op_stats.csv')}
    keys = ('input_reuse_count','weight_reuse_count','partial_sum_spill_count',
            'partial_sum_reload_count','partial_sum_read_bytes','partial_sum_write_bytes',
            'local_buffer_peak_bytes','allocated_storage_bytes')
    for op in range(26):
        for key in keys:
            assert int(ops[op][key]) == oracle.arch[op][key], ('independent dataflow metric',op,key,
                                                            ops[op][key],oracle.arch[op][key])
    return count


def verify_dse_reports(directory, golden=True, check_baseline=False):
    directory = Path(directory)
    summary = verify_reports(directory, schedule_provider=expected_dse_schedule)
    verify_pe_trace(directory, summary)
    verify_dataflow_trace(directory, summary)
    if golden:
        verify_golden(directory, summary['timesteps'])
    if check_baseline:
        # Dữ liệu cố định độc lập với thư mục results/ của người chạy.
        frozen = json.loads((ROOT/'tests/data/baseline.json').read_text(encoding='utf-8'))
        for key, expected in frozen['metrics'].items():
            assert summary[key] == expected, ('frozen baseline regression', key, expected, summary[key])
        for name, expected in frozen['sha256_lf'].items():
            content = (directory/name).read_bytes().replace(b'\r\n', b'\n')
            assert hashlib.sha256(content).hexdigest() == expected, ('baseline file changed', name)
    return summary
