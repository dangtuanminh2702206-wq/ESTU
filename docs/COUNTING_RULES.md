# Quy ước đếm

## Phép toán

Đếm biểu thức trong source C trước tối ưu, không suy ra instruction CPU hoặc số PE/clock RTL.
Không đếm loop index, tính địa chỉ, range validation, tăng counter, format/ghi log hay cast như phép ALU của model.

- `kernel_mul/add/and`: Dense, QK, attention và residual.
- Dense spike bỏ cộng khi input bằng 0. Dense integer tính đủ multiply/add.
- Attention bỏ multiply/add khi V bằng 0, nhưng weight/V đã được load theo tile: skipping ALU không đồng nghĩa bỏ DRAM load.
- QK đếm 16 AND và 16 cộng mỗi cặp. `logical_popcount16=1` mô tả cùng công việc, không cộng thêm vào ALU tổng.
- `decoder_add` đếm cộng vào số spike từng class.
- `total_mul=kernel_mul+lif_mul`; `total_add=kernel_add+lif_add+decoder_add`.

LIF dùng 4 lần wrap bù hai/neuron. Mỗi neuron có 3 nhân, 1 cộng, 5..9 trừ, 5 chia,
4 AND mask, 4 shift tạo modulus, 6 so sánh với threshold dương, 1 logical AND và 1 select reset.
Nếu threshold<=0 thì chỉ 5 so sánh do short-circuit. Bốn phép chia modulus/2 thuộc helper wrap;
compiler có thể thay phép chia hằng số bằng shift nên đây không phải số instruction máy.

## Lời gọi hàm

`function_calls.csv` giữ từng hàm theo tên source: wrapper, compute tile, neuron/wrap,
load/store tensor và read/write element. Tổng compute gồm các call lồng nhau, không bằng 26 op/timestep.
Dòng op=-3 ghi số `estu_run_timestep_profiled` hoàn thành.
`compute_tile_calls` chỉ gồm compute tile, chưa cộng wrapper/neuron/helper/decoder.

## Đọc/ghi và trace

Một `estu_load_tensor` block 4 số int32 gọi `read_element` 4 lần.
Cả hai mức mô tả 16 bytes; logical traffic là 16, không phải 32 bytes.
`memory_calls.csv` tách hai mức để kiểm tra số call. Các buffer staging thực sự nhận dữ liệu và được kernel sử dụng.
Counter thuộc giao diện dữ liệu của model, không đếm `fscanf/fprintf` hoặc filesystem I/O.

`execution_trace.csv` ghi đầy đủ mọi load/write block và compute tile, không truncate.
Load/write có shape, dtype, offset, row stride, element count, byte count.
Compute có shape từng operand; wrapper/neuron/helper chỉ cần counter vì không phải giao diện tile transfer.
Checkpoint dùng peek riêng, không làm tăng counter hoặc thay đổi LRU.

Các cột đầu của execution trace giữ nguyên; các cột thêm ghi config ID, dataflow,
tensor role, PE/lane và `tile_index`. Ở trace này `tile_index` là số compute event
đã phát tại thời điểm ghi hàng: load đầu tiên có 0, compute đầu tiên có 1, store
sau đó có 1. Nó không ghép một-một mọi load với compute vì IS có thể dùng cùng
input cho nhiều compute. `pe_trace.tile` liên kết đúng ordinal của compute event.

## Thay đổi so với bản thống kê cũ

Source đã hợp nhất vào một model dùng int16 cho residual/potential thường và int32 cho classifier.
Số memory call thay đổi theo chia tile và reuse input; không dùng lại tổng call của bản scalar trước.
Phần Score×V hiện dùng phép nhân thực cho V khác0 và có decoder_add riêng.
Output và potential vẫn được so với cùng golden; chỉ có cách thực thi và quy ước đo được mở rộng.

Các byte DRAM là metric khác với logical bytes, xem [MEMORY_MODEL.md](MEMORY_MODEL.md).

## Khi mở rộng sang PE Array

Các quy ước phép toán phía trên tiếp tục đếm công việc đã thực hiện của ESTU theo
phép tính Dense/QK/Attention gốc. Khi chia việc cho cột/lane PE, chúng không
được diễn giải thành đếm mọi biểu thức C trong simulator mới. Loop điều khiển,
chia việc và thao tác mô phỏng phần cứng vẫn nằm ngoài metric thuật toán.

| Metric | Ý nghĩa |
|---|---|
| `pe_dispatch_calls` | Một lần gọi PE cho một tile Dense/QK/Attention. |
| `pe_compute_steps` | Số nhóm công việc đồng bộ lý tưởng thực thi trong PE. |
| `pe_potential_ops` | Cặp output/reduction hợp lệ trước khi kiểm tra zero. |
| `pe_active_slots` | Cặp thực sự tính theo quy tắc zero của khối. |
| `pe_skipped_zero` | Cặp bỏ qua do spike input bằng 0 hoặc V bằng 0. |
| `pe_idle_slots` | Vị trí đuôi cộng vị trí zero bị bỏ qua. |
| `pe_reduction_adds` | Cộng gộp các lane/cột hoạt động của cùng output trong một bước. |

Với mỗi dispatch: `potential_ops=active_slots+skipped_zero`,
`active_slots+idle_slots=steps*pe_rows*pe_cols*lanes`.
`pe_utilization=active_slots/(active_slots+idle_slots)`; tổng run phải dùng tổng
active và tổng slots, không lấy trung bình đều utilization của 26 operation.
Không cộng `pe_reduction_adds` lần nữa vào `kernel_add`: đó là cách gộp thực
hiện cùng dot product, không phải số phép cộng thuật toán phát sinh độc lập.
Sum/LIF/decoder không có dispatch PE trong phiên bản này.

## Phân biệt byte theo từng ranh giới

| Metric | Ranh giới/ý nghĩa |
|---|---|
| `dram_read_bytes`, `dram_write_bytes` | Fill/writeback thật của mô hình shared cache. |
| `logical_read_bytes`, `logical_write_bytes` | Payload load/store tensor giữa shared cache và local staging. |
| `buffer_to_pe_bytes`, `pe_to_buffer_bytes` | Payload giao từ local tới PE và kết quả trả về local. |
| `local_buffer_read_bytes` | `logical_write_bytes + buffer_to_pe_bytes`. |
| `local_buffer_write_bytes` | `logical_read_bytes + pe_to_buffer_bytes`. |

Không cộng các ranh giới với nhau rồi gọi là DRAM traffic. Local read/write
đếm các giao diện đã mô hình hóa; không đếm mọi lần đọc/ghi biến C, zero-init,
hoặc truy cập nội bộ Sum/LIF. Quy tắc giao operand, accumulator và unicast
được mô tả trong [HARDWARE_MODEL.md](HARDWARE_MODEL.md) và
[PE_MAPPING.md](PE_MAPPING.md).

MB báo cáo bằng `bytes/1000000`; dung lượng `*-kb` cấu hình bằng 1024 byte.
Ví dụ cấu hình buffer4KB có 4096 byte, không phải 4000 byte.

## Reuse và partial sum

- `input_reuse_count`: mỗi lần input/score/query đang giữ lại giúp tránh một
  lời gọi load tile tương ứng; không phải số phép nhân dùng lại một input.
- `weight_reuse_count`: hit vào tile W read-only đang resident trong WS, giúp
  tránh một load tile W. Không gán hit giả cho K/V history thay đổi.
- `partial_sum_spill_count`: store một tile accumulator **chưa hoàn tất**.
  Store kết quả cuối không thuộc metric này.
- `partial_sum_reload_count`: load lại tile accumulator từ lần spill trước.
- `partial_sum_read_bytes`, `partial_sum_write_bytes`: số byte tương ứng với
  reload/spill. Đây là phần con đã nằm trong logical bytes và load/store calls.

Cache hit shared LRU và WS local weight hit là hai khái niệm riêng. Một WS hit
không gọi load tensor nên cũng không tạo lần tra shared cache tương ứng.
WS miss vẫn có thể là shared cache hit nếu line trọng số chưa bị loại.

## Tổng hợp qua operation

`op_stats.csv` có metric cho từng operation. Khi tạo `summary.json`/TXT:

- Dùng **max** cho `scratch_active_peak_bytes`, `local_buffer_peak_bytes`,
  `allocated_storage_bytes`. Đây là peak/dung lượng dùng chung, không phải 26
  vùng nhớ độc lập để cộng.
- Dùng **sum** cho số phép toán, call, step, slot, reuse, spill và byte truyền.
- Tính utilization từ tổng slot; không cộng tỷ lệ phần trăm.

`allocated_storage_bytes=local_buffer_bytes` là payload local được cấu hình,
không bao gồm shared cache, metadata host, mảng C dành sẵn hoặc thanh ghi PE.
`local_buffer_peak_bytes` gồm staging đang hoạt động cộng W resident; hai phần
cùng chịu giới hạn local. `scratch_active_peak_bytes` chỉ gồm staging, không
cộng lại W resident khi kernel trỏ trực tiếp vào payload W được giữ bởi WS.

Các CSV `pe_stats`, `dataflow_stats`, `reuse_stats` là góc nhìn riêng của cùng
counter trong `op_stats`; không cộng số liệu giữa các file. Trace dùng để
kiểm chứng hoặc phân tích lịch, không phải một nguồn traffic cần cộng thêm.
