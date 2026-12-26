# Cách các chiến lược được thực thi

Các chiến lược giữ nguyên phép tính ESTU và dữ liệu kết quả. Chúng thay đổi thứ
tự gọi load/compute/store và dữ liệu được giữ lại trong local buffer. PE Array
thực hiện phần tính của mỗi tile; kích thước tile không phải số PE.

## Dense

`tile_m` là số neuron đầu ra, `tile_k` là độ rộng phần đầu vào. Trọng số được lưu
theo `[output][input]`, vì vậy một tile W gồm `rows × reduction` phần tử int8.

| Chiến lược | Thứ tự chính | Dữ liệu giữ lại |
|---|---|---|
| baseline | output tile → input tile | Một output accumulator tile qua toàn bộ K |
| OS | output tile → input tile | Như baseline; baseline đã gần OS ở mức tile |
| IS | input tile → output tile | Một input tile dùng cho nhiều output tile |
| WS | output tile → input tile | Tile trọng số bất biến giữ qua nhiều lần gọi |

IS giữ cả vector accumulator nếu input tile + W tile + vector accumulator vừa
local buffer. Nếu không vừa, chỉ giữ accumulator của output tile hiện tại.
Partial sum chưa hoàn tất được **store thật** vào tensor `current`, sau đó
**load thật** ở lượt input tile tiếp theo. Store kết quả cuối không gọi là spill.

WS chỉ giữ tensor đã đăng ký read-only. Mỗi entry có khóa tensor/vị trí/shape/
stride và payload W đúng số byte của tile. Khi thiếu chỗ, entry LRU bị loại;
lần dùng tiếp theo phải gọi load thật. WS không nhân lưu lượng với một hệ số
ước lượng. Local buffer nhỏ hoặc không có khoảng cách tái sử dụng phù hợp có
thể tạo ra 0 hit, kết quả này vẫn đúng.

`estu_dataflow_invalidate_weights()` xóa residency WS một cách tường minh.
Đây không phải API sửa tensor read-only hoặc bảo đảm coherence khi host tự sửa
backing storage; muốn thay model phải tạo runtime mới và đăng ký model mới.

## QK và Attention

QK baseline/IS nạp query một lần, dùng qua các tile history. OS/WS nạp query
theo từng tile history. Các tile key là dữ liệu thay đổi theo thời gian, chỉ
dùng trong lần gọi hiện tại, không giữ qua timestep như trọng số Dense.

Attention baseline/OS duyệt output dimension trước, giữ accumulator qua history.
IS duyệt history trước, giữ score tile để dùng cho các output dimension. Nếu
không giữ được toàn bộ 16 accumulator, partial sum cũng được spill/reload thật.
WS dùng lịch giống OS cho Attention; V history thay đổi nên không có reuse WS
giả hoặc cache dùng kết quả cũ. WS và OS có thể cho cùng số load ở phép tính này.

Sum và LIF giữ lịch cũ, cùng chịu giới hạn local buffer.

## Dung lượng và thống kê

Local buffer chứa payload đang hoạt động cộng payload W đang resident. Mỗi
stage phải chừa đủ chỗ trước khi nạp dữ liệu. WS phải loại entry cũ nếu stage
mới cần chỗ. Config không đủ chỗ tối thiểu cho một stage bị từ chối.

- `local_peak`: payload hoạt động + W resident lớn nhất của operation.
- `allocated_storage`: dung lượng payload local buffer đã cấu hình.
- `scratch_peak`: payload staging hoạt động; WS có thể trỏ trực tiếp vào W resident.
- `input_reuse`, `weight_reuse`: số lần tránh được **một lời gọi load tile**,
  không phải số phép toán dùng chung một phần tử.
- `psum_spills/reloads`: số lời gọi store/load partial sum trung gian;
  `psum_*_bytes` là phần byte tương ứng, đã nằm trong traffic load/store tổng.

Dung lượng trên là mô hình phần cứng giả định, không phải tổng RAM tiến trình C:
metadata LRU, mảng C dành sẵn và stack của máy chủ được tách khỏi payload buffer.
CPU runtime cũng không phải độ trễ FPGA hay số chu kỳ phần cứng thực tế.

`dataflow_trace.csv` ghi reuse/retain/evict/invalidate, spill/reload và lựa chọn
giữ toàn bộ accumulator. Các entry W dùng tensor name, offset và stride thay
địa chỉ con trỏ, để có thể kiểm tra độc lập qua các lần chạy.

## Kiểm chứng nhỏ bằng tay

`tests/test_dataflow.c` dùng Dense 5 đầu vào, 20 đầu ra, M2/K2/H1:

| Lịch | Local | Load | Store | Compute tile |
|---|---:|---:|---:|---:|
| baseline/OS | 64 B | 60 | 10 | 30 |
| IS giữ đủ acc | 128 B | 33 | 10 | 30 |
| IS spill acc | 64 B | 53 | 30 | 30 |
| WS lần đầu | 128 B | 60 | 10 | 30 |
| WS lần kế, W còn resident | 128 B | 30 | 10 | 30 |

Mỗi lịch đều cho cùng 100 phép nhân và 100 phép cộng Dense integer. Kiểm thử
còn kiểm Attention full/spill, capacity, invalidation, tensor writable và QK.

## Diễn giải hai cấu hình trong báo cáo

- Với M = 8, K = H = 32, cache chung 4 KiB và bộ đệm cục bộ 8 KiB, IS giảm số lần nạp từ 120.360 xuống 92.448. Lưu lượng DRAM tăng 48,80% khi IS quay lại đọc nửa sau của những dòng trọng số đã bị thay thế. Kết quả phụ thuộc K và dung lượng cache.
- Với WS và LRU, M = 8, K = H = 32, cache 4 KiB, PE 1×1, thứ tự duyệt lặp vòng khiến các tile sắp cần bị loại ở 38 KiB. 39 KiB đủ chứa 39.744 byte trọng số nhưng chỉ dư 192 byte. Khi mức dùng cực đại là 40.304 byte, bộ đệm 40 KiB đủ chỗ cho cả phần đang tính. Lưu lượng lúc đó bằng mức 64 KiB.
