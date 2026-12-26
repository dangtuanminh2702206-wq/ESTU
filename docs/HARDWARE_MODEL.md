# Phạm vi mô hình kiến trúc

Code là mô hình C chức năng của ESTU, có thực thi tile, dataflow và cách chia
việc lên PE Array. Kết quả có thể dùng để khảo sát số phép toán, số lời gọi,
lưu lượng và mức sử dụng PE theo các giả định dưới đây. Code chưa mô phỏng RTL
theo từng chu kỳ và chưa đo độ trễ, công suất hoặc tài nguyên FPGA.

## Ba ranh giới dữ liệu

```text
DRAM backing storage
       ↕ cache-line fill / dirty writeback
Shared cache/buffer: fully associative LRU, write-back, write-allocate
       ↕ estu_load_tensor / estu_store_tensor
Local tensor buffer: tile đang hoạt động + tile W giữ lại bởi WS
       ↕ giao operand/accumulator vào PE, nhận kết quả PE
PE Array: hàng xử lý output, cột và lane chia reduction
```

| Ranh giới | Counter đọc/đi vào | Counter ghi/đi ra |
|---|---|---|
| DRAM ↔ shared cache | `dram_read_bytes` | `dram_write_bytes` |
| Shared cache ↔ local tensor | `logical_read_bytes` | `logical_write_bytes` |
| Local tensor ↔ PE | `buffer_to_pe_bytes` | `pe_to_buffer_bytes` |

Một byte dữ liệu có thể đi qua nhiều ranh giới. Các hàng trong bảng là các
phép đo khác nhau; không cộng chúng rồi gọi là tổng byte DRAM. Các counter
partial sum là phần con của traffic tensor, cũng không được cộng thêm lần nữa.

Shared cache có line 64 byte, giữ dữ liệu giữa các operation/timestep, bắt đầu
rỗng ở runtime mới. Store có thể tạo read-for-ownership; dirty eviction và
flush cuối inference đều tạo writeback. Vì vậy số byte DRAM khác số byte yêu
cầu của tensor. Xem [MEMORY_MODEL.md](MEMORY_MODEL.md).

## Tile và dataflow

Dense dùng `tile_m` output neuron và `tile_k` input phần tử. QK/Attention dùng
thêm `history_tile` token lịch sử. Phần đuôi không chia hết chỉ nạp/tính phần
hợp lệ, không đọc tensor ra ngoài phạm vi.

Baseline Dense đã giữ accumulator qua các tile input nên gần OS ở mức vòng
lặp. IS đổi thứ tự để giữ input/score cho nhiều output tile; thiếu chỗ giữ hết
accumulator sẽ thực sự spill/reload tensor partial sum. WS giữ tile W
read-only qua các lần gọi, có giới hạn dung lượng và LRU. K/V history là dữ
liệu thay đổi nên không được giả vờ giữ lâu như W. Một số operation có lịch
WS và OS giống nhau; không gán hệ số lưu lượng để ép kết quả khác nhau.

Chi tiết và ví dụ đếm bằng tay ở [DATAFLOW_STRATEGIES.md](DATAFLOW_STRATEGIES.md).

## Dung lượng phần cứng giả định và RAM của chương trình C

Hai cấu hình độc lập:

- `buffer_bytes`: payload shared cache, không tính metadata cache.
- `local_buffer_bytes`: payload local tensor buffer, gồm staging đang hoạt động
  và mọi W resident. Dung lượng hỗ trợ 64..65536 byte theo bội số 64; còn phải
  đủ cho stage lớn nhất của cấu hình tile đã chọn.

`allocated_storage_bytes` bằng dung lượng local payload đã cấu hình.
`local_buffer_peak_bytes` là payload local lớn nhất thực sự hoạt động, kể cả W
resident. `scratch_active_peak_bytes` chỉ là phần staging đang hoạt động; khi
WS dùng trực tiếp W resident, không tạo thêm một bản tile W trong staging.
Ba số này có ý nghĩa khác nhau và dùng phép **max** khi tổng hợp qua operation.

Các con số trên không phải tổng RAM/stack của tiến trình C. Chúng không tính
metadata LRU, con trỏ, mảng C dành sẵn nhưng không hoạt động, workspace backing,
hoặc biến để mô phỏng accumulator/thanh ghi PE. Chẳng hạn Dense dành sẵn tối
đa 4992 byte mảng payload theo source ở caller; dispatch PE còn có mảng
`qk_acc[200]` 800 byte của máy chủ. Đây không phải bằng chứng phần cứng cần
đúng ngần ấy SRAM/register. Chưa có bộ tính dung lượng thanh ghi PE theo số PE.

Mỗi stage đặt trước working payload, WS phải loại W cũ nếu cần, rồi mới load.
Nếu không đủ chỗ cho một stage tối thiểu, chương trình từ chối cấu hình.
Thiếu chỗ cho toàn bộ accumulator IS có thể được giải quyết bằng spill, nhưng
không được cho phép một input/W/output tile đơn lẻ vượt local capacity.

## PE Array và ý nghĩa số bước

Mỗi hàng PE xử lý một đầu ra; cột và SIMD lane chia phần reduction của đầu ra
đó. Dense/Attention dùng `mac_lanes_per_pe`; QK dùng `and_lanes_per_pe`.
Với tile có `O` đầu ra và `K` reduction:

```text
steps = ceil(O / pe_rows) × ceil(K / (pe_cols × lanes))
slots = steps × pe_rows × pe_cols × lanes
potential_ops = O × K
```

Dense integer/QK tính mọi cặp hợp lệ. Dense spike bỏ cộng khi input bằng 0;
Attention bỏ nhân/cộng khi V bằng 0. `pe_active_slots` đếm cặp thực sự tính;
`pe_idle_slots` gồm đuôi và cặp bỏ qua số 0. Mô hình vẫn phát cùng lịch bước
khi có zero, chưa nén spike thành lịch thưa. Utilization là active/slots.

`pe_compute_steps` chỉ bao phủ Dense, QK, Attention; Sum, LIF, decoder giữ lịch
scalar và vẫn được đếm riêng trong các metric phép toán/call của ESTU.
Các bước PE là nhóm công việc lý tưởng, chưa gồm thời gian load/store, stall,
pipeline, cây reduction, giới hạn cổng SRAM, interconnect hoặc clock thực tế.
Vì vậy không đổi tên số bước thành số chu kỳ FPGA, cũng không suy ra speedup
toàn inference chỉ từ tỷ lệ giảm bước PE.

Xem ví dụ PE 2×2, lane2 trong [PE_MAPPING.md](PE_MAPPING.md).

## Byte giao vào và nhận từ PE

Mô hình hiện tại dùng unicast. Mỗi cặp tensor hợp lệ giao đủ hai operand, kể cả
operand sau đó gây bỏ qua vì số 0. Không có broadcast/multicast miễn phí:

| Khối | Byte operand/cặp | Accumulator đầu dispatch | Kết quả cuối dispatch |
|---|---:|---:|---:|
| Dense spike | 2 | 4 byte/output | 4 byte/output |
| Dense integer | 3 | 4 byte/output | 4 byte/output |
| QK | 2 | 0, khởi đầu từ hằng 0 | 1 byte/output |
| Attention | 2 | 4 byte/output | 4 byte/output |

Spike hiện chiếm một byte, chưa đóng gói bit. QK vẫn thực hiện 16 AND và phép
cộng cho một cặp query/key; không được coi logical popcount16 là instruction
popcount phần cứng thực tế.

Thay đổi PE Array chủ yếu thay steps/idle/utilization. Với cùng tile và cùng
unicast policy, tổng byte operand giao PE không tự giảm khi tăng số PE. Muốn
khảo sát lợi ích broadcast hoặc multicast cần bổ sung một mô hình kết nối và
cách đếm mới một cách tường minh.

`local_buffer_read_bytes = logical_write_bytes + buffer_to_pe_bytes`.
`local_buffer_write_bytes = logical_read_bytes + pe_to_buffer_bytes`.
Đây là lưu lượng ở các giao diện được mô hình hóa, không phải toàn bộ lệnh
đọc/ghi biến C. Chưa đếm riêng thao tác khởi tạo accumulator bằng 0, truy cập
nội bộ Sum/LIF, hoặc mọi truy cập thanh ghi trong PE.

## Tính đúng và giới hạn kết luận

Đổi lịch/PE phải giữ nguyên output và potential so với golden độc lập. Các
counter phép toán đã thực hiện của ESTU không tự giảm khi thêm PE. Cộng gộp lane/cột
được ghi riêng qua `pe_reduction_adds` để mô tả cách thực hiện; không cộng nó
lần nữa vào `kernel_add` như các phép toán thuật toán mới.

## Nguồn tham khảo và phạm vi giả định

- [ESTU chính thức](https://github.com/EOLAB-2025/ESTU/tree/main/Main_ESTU)
  là nguồn của mạng, fixture và golden, được ghi rõ trong [nguồn dữ liệu](../tests/data/README.md).
- [Timeloop: mapping](https://timeloop.csail.mit.edu/v4/output-formats/mapping)
  phân biệt tiling, thứ tự vòng lặp và ánh xạ song song. Project dùng các khái niệm
  này để mô tả lịch thực thi cụ thể, không chỉ đặt tên dataflow.
- [Gemmini](https://github.com/ucb-bar/gemmini) là ví dụ accelerator có cấu hình
  array/dataflow. Project này không dùng tham số Gemmini để suy ra FPGA ESTU gốc.

Capacity, unicast policy, cách ánh xạ output/reduction và các nhóm PE/lane trong
project là giả định phục vụ khảo sát, không phải thông số PE chính thức của ESTU.

Lưu lượng DRAM là phép truyền của mô hình phần mềm, không phải đo trên máy
thật. `cpu_seconds_with_trace_and_checkpoints` gồm chi phí mô phỏng và ghi file,
không phải latency của accelerator. Chưa có kết luận về area, LUT/DSP/BRAM,
tần số, năng lượng hoặc băng thông vật lý nếu chỉ dựa vào các CSV hiện tại.
