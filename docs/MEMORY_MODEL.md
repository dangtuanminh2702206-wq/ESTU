# Mô hình DRAM và cache/buffer

## Cách dữ liệu thực sự di chuyển

Mỗi tensor đăng ký một vùng backing array đóng vai DRAM.
`load_tensor` đi qua cache rồi copy vào array staging, compute dùng chính array đó,
`store_tensor` ghi vào cache. Backing array chỉ được cập nhật khi dirty line bị evict hoặc flush.
Các region chồng lấn bị từ chối để tránh hai tag độc lập cho cùng dữ liệu.

Chính sách cố định trong đợt thực nghiệm:

- Fully associative, thay thế LRU; cold cache ở đầu mỗi inference.
- Cache line 64 bytes; cuối tensor ngắn hơn 64 chỉ truyền số byte hợp lệ.
- Write-back: dirty line chưa lập tức đi về DRAM.
- Write-allocate: store miss cũng nạp line cũ, kể cả store phủ cả line.
- Không prefetch, không nén/packing spike, không mô phỏng burst/DRAM controller.
- Địa chỉ cache line tính tương đối theo từng tensor region; hai tensor nhỏ không chung line.

`dram_read_bytes` cộng đúng số byte memcpy từ backing vào cache khi miss.
`dram_write_bytes` cộng byte ghi trả do eviction và flush cuối. Gọi finish lần hai không ghi thêm.
Fill thuộc op yêu cầu dữ liệu; writeback được quy cho op ghi dirty line gần nhất.
`dram_traffic.csv` phân loại theo tensor, `op_stats.csv` phân loại theo op; tổng phải khớp nhau.

## Các dung lượng khác nhau

`buffer_bytes` là data capacity của cache mô phỏng, không gồm tag/LRU metadata.
`scratch_active_peak_bytes` là số byte staging data đang dùng cho tile lớn nhất.
Code C dự trữ các array local theo giới hạn tối đa; hàm dense_profiled dành tối đa 4.992 byte cho các mảng dữ liệu (256 byte đầu vào, 4.096 byte trọng số, 512 byte tổng tích lũy toàn lớp và 128 byte tổng theo tile),
chưa tính stack control hoặc shape-format của helper. Đây khác mức data đang dùng của tile nhỏ.
`workspace_backing_bytes` là backing storage cho tensor trung gian và input snapshots, không phải cache capacity.

1 MB tương ứng 1.000.000 byte. Logical read/write bytes là kích thước yêu cầu tensor;
DRAM bytes còn phụ thuộc cache residency, reuse, write-allocate, eviction và dirty flush.
Không dùng logical bytes làm DRAM traffic hay cộng thêm block bytes vào element bytes.

## Kiểm chứng độc lập

Unit test tính tay LRU hit/miss, dirty writeback, partial last line, readonly và overlapping region.
Python đọc trace load/write, replay LRU bằng OrderedDict và tính lại fill/writeback bytes cho từng op.
Oracle không lấy hit/miss từ trạng thái cache C. Test cố ý sửa các bảng byte đồng bộ vẫn bị replay phát hiện.
Checkpoint observer và bật/tắt trace được kiểm tra cho cùng traffic.

Mô hình này phục vụ so sánh dataflow C. Chưa phải traffic đo bằng performance counter CPU,
transaction FPGA, BRAM/SPRAM, latency/power/energy hoặc kết luận tốc độ phần cứng.
