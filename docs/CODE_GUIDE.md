# Đọc mã theo một lần suy luận

## 1. Từ dữ liệu đến lớp dự đoán

Mở [main.c](../src/main.c) và tìm `main()`. Chương trình đọc tùy chọn bằng [cli.c](../src/cli.c), nạp trọng số qua [io.c](../src/io.c) rồi gọi `prepare_input()`. Với tín hiệu raw, [preprocess.c](../src/preprocess.c) chuyển 16 kênh thành 16 cặp spike tăng và giảm.

Trong `inference()`, chương trình đặt lại trạng thái **một lần trước vòng lặp**. Mỗi lượt, `input_stream[t]` đi vào `estu_run_timestep_profiled()` trong [model.c](../src/model.c). Điện thế neuron và lịch sử K, V được giữ lại cho bước tiếp theo.

| Op | Dữ liệu đi qua |
|---|---|
| 0–2 | Chiếu 32 spike thành 64 đặc trưng rồi cộng hai nhánh embedding để tạo X. |
| 3–7 | Tạo Query và bổ sung Key cho từng head. |
| 8–11 | Mỗi head đối chiếu Query với các Key từ bước 0 đến bước hiện tại. |
| 12–19 | Bổ sung Value, nhân điểm QK với lịch sử Value và chạy LIF cho từng head. |
| 20–24 | Ghép bốn head, chiếu đầu ra, cộng residual, chạy MLP và cộng residual lần nữa. |
| 25 | Tạo 13 spike phân lớp và gọi `decode_output()`. |

`classes` lưu 13 spike hiện tại. `output->spike_counts` lưu tổng đến thời điểm đó. Cuối vòng lặp, `estu_predict()` chọn lớp có nhiều spike nhất. [report.c](../src/report.c) ghi các spike theo thời gian và in kết quả.

## 2. Đi sâu vào op0

Theo `dense_lif()` từ [model.c](../src/model.c) sang [kernels.c](../src/kernels.c). Với cấu hình M = 8 và K = 32, ma trận trọng số 64 × 32 được chia thành 8 nhóm hàng. Mỗi nhóm lấy 32 spike và 8 × 32 trọng số, tính ra 8 dòng điện. Sau 8 nhóm ta có 64 dòng điện. LIF cập nhật 64 điện thế và phát 64 spike.

[operators.c](../src/operators.c) và [lif.c](../src/lif.c) cung cấp các hàm gọi riêng từng toán tử. Mã tính theo tile được dùng chung trong [kernels.c](../src/kernels.c).

## 3. Quan sát một lần load, compute và store

Sau khi biên dịch, chạy một bước để tệp trace dễ đọc.

```powershell
.\build\estu_sim.exe data 1 --input binary --stats-dir results/step1
```

Mở `results/step1/execution_trace.csv`, lọc `op = 0`. Dòng `load` có kích thước và số byte của tensor. Dòng `compute` ghi hình dạng toán hạng. Dòng `write` chỉ vùng kết quả được lưu.

- [runtime.c](../src/runtime.c) ghi nhận yêu cầu đọc, ghi và tính toán. [buffer.c](../src/buffer.c) kiểm tra dữ liệu đã có trong cache hay phải nạp từ DRAM.
- [dataflow.c](../src/dataflow.c) quản lý dữ liệu được giữ lại. [pe_array.c](../src/pe_array.c) chia công việc cho các PE và lane.
- [statistics.c](../src/statistics.c) tổng hợp số đo. So sánh `op_stats.csv` với `dram_traffic.csv` để phân biệt yêu cầu từ toán tử với lượng dữ liệu thực sự qua biên DRAM mô phỏng.

## 4. Tìm nguyên nhân khi một phép so sánh sai

[check_pipeline.py](../tests/check_pipeline.py) đối chiếu đầu ra theo thời gian với [reference.py](../tests/reference.py). Khi có chênh lệch, dùng các cột `t`, `op`, `head`, `index` và `kind` để tìm phần tử đầu tiên. Nếu đầu ra đúng nhưng số byte sai, xem [execution_checks.py](../tests/execution_checks.py). Nếu chênh lệch ở lịch PE hoặc dữ liệu giữ trong local buffer, xem [dse_checks.py](../tests/dse_checks.py).
