"""Oracle độc lập: lịch tensor + replay LRU từ yêu cầu load/write, không đọc cache C."""
from collections import Counter, OrderedDict, defaultdict
import csv
import gzip
import json
from pathlib import Path

if not __debug__:
    raise SystemExit("Verification requires assertions. Disable -O and PYTHONOPTIMIZE.")

DENSE = {0:(32,64,True),1:(64,64,True),3:(64,64,False),
         **{op:(64,16,False) for op in (*range(4,8),*range(12,16))},
         20:(64,64,True),22:(64,128,False),23:(128,64,True),25:(64,13,False)}
TILE_FUNCTIONS = {'compute_dense_spike_tile','compute_dense_integer_tile','compute_qk_tile',
                  'compute_attention_tile','compute_sum_tile','compute_lif_tile','decode_output'}
MEMORY_FUNCTIONS = {'estu_load_tensor','estu_store_tensor','read_element','write_element'}


def csv_rows(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', newline='', encoding='utf-8') as file:
        yield from csv.DictReader(file)


def expected_schedule(config):
    T, M, K, H = (config[k] for k in ('timesteps','tile_m','tile_k','history_tile'))
    ceil = lambda value, size: (value+size-1)//size
    history = T*(T+1)//2
    history_tiles = sum(ceil(t,H) for t in range(1,T+1))
    calls, data = Counter(), {}
    def add(op, fn, n): calls[op,fn] += n
    def lif(op, neurons):
        n = ceil(neurons,M)*T
        for fn in ('estu_lif_profiled',): add(op,fn,T)
        add(op,'compute_lif_tile',n)
        add(op,'lif_neuron',neurons*T)
        add(op,'wrap_signed',neurons*T*4)
        return n
    for op,(inputs,outputs,spike) in DENSE.items():
        blocks = ceil(outputs,M)*T
        compute = blocks*ceil(inputs,K)
        add(op,'dense_lif',T)
        add(op,'estu_dense_spike_profiled' if spike else 'estu_dense_integer_profiled',T)
        add(op,'compute_dense_spike_tile' if spike else 'compute_dense_integer_tile',compute)
        lif(op,outputs)
        width = 1 if spike else 2
        state_width = 4 if op == 25 else 2
        read_elements = ceil(outputs,M)*inputs*T + inputs*outputs*T + 2*outputs*T
        read_bytes = ceil(outputs,M)*inputs*T*width + inputs*outputs*T + outputs*T*(4+state_width)
        write_elements = 3*outputs*T
        write_bytes = outputs*T*(4+state_width+1)
        loads, stores = 2*compute+2*blocks, 3*blocks
        if op == 25:
            add(op,'decode_output',T)
            loads += T; read_elements += 13*T; read_bytes += 13*T
        data[op] = (loads,stores,read_elements,write_elements,read_bytes,write_bytes)
    for op in (2,21,24):
        blocks = ceil(64,M)*T
        add(op,'estu_sum_profiled',T); add(op,'compute_sum_tile',blocks)
        data[op] = (2*blocks,blocks,128*T,64*T,(2 if op == 2 else 3)*64*T,128*T)
    for op in range(8,12):
        add(op,'estu_qk_profiled',T); add(op,'compute_qk_tile',history_tiles)
        data[op] = (T+history_tiles,history_tiles,16*T+16*history,history,16*T+16*history,history)
    for op in range(16,20):
        groups = ceil(16,M)
        add(op,'estu_attention_profiled',T)
        add(op,'compute_attention_tile',groups*history_tiles)
        blocks = lif(op,16)
        data[op] = (2*groups*history_tiles+2*blocks,3*blocks,
                    history*(groups+16)+32*T,48*T,history*(groups+16)+96*T,112*T)
    for op,(loads,stores,read_el,write_el,_,_) in data.items():
        add(op,'estu_load_tensor',loads); add(op,'estu_store_tensor',stores)
        add(op,'read_element',read_el); add(op,'write_element',write_el)
    return calls,data


def verify_reports(directory, trace=True, schedule_provider=None):
    directory = Path(directory)
    summary = json.loads((directory/'summary.json').read_text())
    ops = {int(r['op']):{k:int(v) for k,v in r.items() if k != 'op'}
           for r in csv_rows(directory/'op_stats.csv')}
    functions = Counter({(int(r['op']),r['function']):int(r['calls'])
                         for r in csv_rows(directory/'function_calls.csv') if int(r['op']) >= 0})
    expected,data = (schedule_provider or expected_schedule)(summary)
    assert functions == expected, ('function schedule', functions-expected, expected-functions)
    assert len(ops) == 26
    for op,values in data.items():
        for key,value in zip(('load_calls','write_calls','element_read_calls','element_write_calls',
                              'logical_read_bytes','logical_write_bytes'),values,strict=True):
            assert ops[op][key] == value, (op,key,ops[op][key],value)
        assert ops[op]['compute_function_calls'] == sum(n for (o,fn),n in functions.items()
                                                      if o == op and fn not in MEMORY_FUNCTIONS)
        n = functions[op,'lif_neuron']
        for key,ratio in {'mul':3,'add':1,'div':5,'bit_and':4,'shift':4,'compare':6,
                          'logical_and':1,'select':1,'wraps':4}.items():
            assert ops[op]['lif_'+key] == ratio*n
        assert 5*n <= ops[op]['lif_sub'] <= 9*n
        assert ops[op]['total_mul'] == ops[op]['kernel_mul']+ops[op]['lif_mul']
        assert ops[op]['total_add'] == ops[op]['kernel_add']+ops[op]['lif_add']+ops[op]['decoder_add']
    for key in ops[0]:
        peaks = {'scratch_active_peak_bytes','local_buffer_peak_bytes','allocated_storage_bytes'}
        total = max(r[key] for r in ops.values()) if key in peaks else sum(r[key] for r in ops.values())
        assert summary[key] == total, key
    for row in csv_rows(directory/'memory_calls.csv'):
        op = ops[int(row['op'])]
        read = row['direction'] == 'read'
        assert int(row['elements']) == op['element_read_calls' if read else 'element_write_calls']
        assert int(row['logical_bytes']) == op['logical_read_bytes' if read else 'logical_write_bytes']
        if row['level'] == 'element': assert row['calls'] == row['elements']
        else: assert int(row['calls']) == op['load_calls' if read else 'write_calls']
    regions = {r['tensor']:r for r in csv_rows(directory/'dram_traffic.csv')}
    for direction in ('read','write'):
        assert sum(int(r['dram_'+direction+'_bytes']) for r in regions.values()) == summary['dram_'+direction+'_bytes']
        assert abs(summary['dram_'+direction+'_MB'] - summary['dram_'+direction+'_bytes']/1e6) < 1e-8
    for name,row in regions.items():
        if name.startswith('W_'): assert int(row['dram_write_bytes']) == 0
        if name.startswith('input_'): assert int(row['storage_bytes']) == 32
    if not trace: return summary

    path = directory/'execution_trace.csv'
    if not path.exists(): path = directory/'execution_trace.csv.gz'
    cache = OrderedDict()
    capacity = summary['buffer_bytes']//summary['line_bytes']
    line_bytes = summary['line_bytes']
    oracle = defaultdict(Counter)
    traced_calls = Counter()
    read_elements,write_elements,read_bytes,write_bytes = (Counter() for _ in range(4))
    count = 0
    def writeback(key,owner):
        name,line = key
        n = min(line_bytes,int(regions[name]['storage_bytes'])-line*line_bytes)
        oracle[owner]['dram_write_bytes'] += n
        oracle[owner]['writebacks'] += 1
    for row in csv_rows(path):
        count += 1
        t,op,head = (int(row[k]) for k in ('t','op','head'))
        assert 0 <= t < summary['timesteps'] and 0 <= op < 26
        expected_head = next((op-start for start in (4,8,12,16) if start <= op < start+4),-1)
        assert head == expected_head
        fn = row['function']
        traced_calls[op,fn] += 1
        if row['stage'] == 'compute':
            assert fn in TILE_FUNCTIONS
            shapes = [tuple(map(int,row[k].removesuffix('_counts').split('x')))
                      for k in ('a_shape','b_shape','out_shape') if row[k] != '-']
            assert all(len(s)==2 and min(s)>0 for s in shapes)
            a,b,out = (shapes if len(shapes)==3 else [shapes[0],None,shapes[-1]])
            if fn.startswith('compute_dense'):
                assert a[0]==1 and a[1]==b[1] and b[0]==out[0] and out[1]==1
                assert b[0]<=summary['tile_m'] and b[1]<=summary['tile_k']
            elif fn == 'compute_qk_tile':
                assert a==(1,16) and b[1]==16 and out==(b[0],1)
                assert b[0]<=min(summary['history_tile'],t+1)
            elif fn == 'compute_attention_tile':
                assert a[0]==1 and a[1]==b[0] and out==(1,b[1])
                assert b[0]<=min(summary['history_tile'],t+1) and b[1]<=min(summary['tile_m'],16)
            elif fn in ('compute_sum_tile','compute_lif_tile'):
                assert a==b==out and a[0]==1 and a[1]<=summary['tile_m']
            else:
                assert a==out==(1,13)
            continue
        assert row['stage'] in ('load','write')
        write = row['stage']=='write'
        assert fn==('estu_store_tensor' if write else 'estu_load_tensor')
        width = {'spike':1,'i8':1,'i16':2,'i32':4}[row['dtype']]
        rows,cols,offset,stride = (int(row[k]) for k in ('rows','cols','offset_bytes','stride_bytes'))
        assert min(rows,cols)>0 and stride>=cols*width and offset%width==stride%width==0
        assert int(row['elements'])==rows*cols and int(row['logical_bytes'])==rows*cols*width
        name = row['tensor']; storage=int(regions[name]['storage_bytes'])
        assert offset+(rows-1)*stride+cols*width<=storage
        (write_elements if write else read_elements)[op] += rows*cols
        (write_bytes if write else read_bytes)[op] += rows*cols*width
        # Replay theo từng cache line của mỗi hàng. Nhiều element trên cùng line
        # không đổi thứ tự LRU; số hits suy ra từ số element đã kiểm tra phía trên.
        for i in range(rows):
            start=offset+i*stride; end=start+cols*width
            for line in range(start//line_bytes,(end-1)//line_bytes+1):
                key=(name,line)
                if key in cache:
                    dirty,owner=cache.pop(key)
                else:
                    oracle[op]['cache_misses'] += 1
                    oracle[op]['line_fills'] += 1
                    oracle[op]['dram_read_bytes'] += min(line_bytes,storage-line*line_bytes)
                    if len(cache)==capacity:
                        evicted,(dirty,owner)=cache.popitem(last=False)
                        oracle[op]['evictions'] += 1
                        if dirty: writeback(evicted,owner)
                    dirty,owner=False,-1
                cache[key]=(True,op) if write else (dirty,owner)
    for key,(dirty,owner) in cache.items():
        if dirty: writeback(key,owner)
    assert count == summary['trace_rows']
    for op in range(26):
        for fn in TILE_FUNCTIONS|{'estu_load_tensor','estu_store_tensor'}:
            assert traced_calls[op,fn] == functions[op,fn], (op,fn)
        assert read_elements[op]==ops[op]['element_read_calls']
        assert write_elements[op]==ops[op]['element_write_calls']
        assert read_bytes[op]==ops[op]['logical_read_bytes'] and write_bytes[op]==ops[op]['logical_write_bytes']
        for key in ('dram_read_bytes','dram_write_bytes','cache_misses','line_fills','writebacks','evictions'):
            assert oracle[op][key] == ops[op][key], ('independent cache replay',op,key,oracle[op][key],ops[op][key])
        assert ops[op]['cache_hits']==read_elements[op]+write_elements[op]-oracle[op]['cache_misses']
    return summary
