# Kết quả khảo sát ESTU

[Bảng summary.csv](summary.csv) trích các cột chính từ `experiment_results.csv` của lần chạy đủ 66 cấu hình. Mỗi dòng là một lần suy luận trên cùng bộ trọng số. Để tái lập, chạy `python build.py --experiments` ở thư mục gốc sau khi cài `requirements.txt`.

## Thực nghiệm A–D trên cùng tài nguyên

Chạy riêng bốn cấu hình bằng `python build.py --study controlled`. Script tạo kết quả tại `results/study_controlled/`. Muốn giữ lần chạy trước, thêm `--results-dir results/controlled_2`.

Tất cả dùng PE Array 16×16, một lane mỗi PE, cache 4 KiB, local buffer 64 KiB, H = 32 và 200 timestep. A là đối chứng của nhóm này, khác cấu hình `baseline` toàn bộ khảo sát vốn dùng một PE và local buffer 8 KiB.

| Điểm | Dataflow | M | K | Load | Compute | Store | DRAM (MB) | Bước PE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | baseline | 8 | 32 | 120360 | 61136 | 56912 | 12.501840 | 78624 |
| B | baseline | 16 | 32 | 62136 | 32024 | 29912 | 12.543824 | 42016 |
| C | WS | 16 | 32 | 48726 | 32024 | 29912 | 4.199370 | 42016 |
| D | WS | 16 | 64 | 41289 | 24624 | 29912 | 4.199370 | 42016 |

Từ A đến B, tăng M giúp giảm 46,56% số bước PE. Từ B đến C, WS giảm 66,52% tổng byte DRAM. Từ C đến D, tăng K làm giảm 23,11% số lần gọi compute theo tile và 15,26% số lần load. Hai điểm cuối bằng nhau về số bước PE, số lần store và lưu lượng DRAM. D phù hợp khi ưu tiên thêm số lần gọi ít hơn. Mô hình chưa đo độ trễ FPGA.

[CSV A–D](controlled.csv) · [Lưu lượng DRAM và bước PE](22_controlled_dram_steps.png) · [Load, compute, store và PE utilization](23_controlled_calls_utilization.png)

## 1. Khi nào PE Array cần tile lớn hơn?

![Tỷ lệ vị trí hoạt động, bỏ qua số 0 và trống theo M và số PE](20_pe_tile_utilization.png)

Trên mảng **16×16**, tăng M từ 8 lên 16 giúp nhiều hàng PE nhận được việc cùng lúc. Tỷ lệ hoạt động tăng từ **28,68% lên 53,67%**, còn số bước PE giảm từ **78.624 xuống 42.016**. Khi tăng M lên 32, số bước giữ nguyên. Với mảng 8×8, cả ba giá trị M đều cho 166.400 bước.

Mỗi thanh biểu diễn tổng số vị trí mà lịch tính có thể phân công. Ba phần được tính từ các cột trong CSV.

| Thành phần | Số vị trí |
|---|---|
| Có thực hiện phép tính | `pe_active_slots` |
| Bỏ qua do toán hạng bằng 0 | `pe_skipped_zero` |
| Trống do kích thước tile hoặc tensor | `pe_idle_slots - pe_skipped_zero` |

Chia từng số cho `pe_active_slots + pe_idle_slots` để nhận tỷ lệ. Tổng số có thể lệch 0,01 điểm phần trăm sau khi làm tròn. Tỷ lệ bỏ qua do số 0 tính theo vị trí PE nên không thể dùng trực tiếp làm tỷ lệ spike bằng 0 của mạng.

## 2. Bộ đệm WS cần bao nhiêu KiB?

![Lưu lượng DRAM và số lần tái sử dụng trọng số theo dung lượng bộ đệm WS](21_ws_buffer_threshold.png)

Trong 13 mức đã đo, **39 KiB** là mức đầu tiên phát sinh tái sử dụng. Từ 38 lên 40 KiB, tổng lượng đọc và ghi DRAM giảm từ 12,501840 xuống 4,198922 MB, tương ứng **66,41%**. Các mức 41, 42, 48 và 64 KiB cùng cho kết quả 4,198922 MB.

Chín ma trận trọng số chiếm 39.744 byte. Bộ đệm còn phải chứa các toán hạng đang dùng. Với WS ở 40 KiB, bộ đệm cục bộ dùng tối đa 40.304 byte. Dung lượng 39 KiB chỉ tương ứng 39.936 byte, trong khi 40 KiB có 40.960 byte. Điều này giải thích vì sao 39 KiB bắt đầu có tái sử dụng, còn 40 KiB mới đạt lưu lượng thấp nhất trong nhóm.

Kết luận trên áp dụng với M = 8, K = H = 32, PE 1×1, cache chung 4 KiB và một mẫu ở 200 bước. Đổi kích thước tile hoặc cách tổ chức bộ nhớ có thể làm thay đổi ngưỡng này.

[Xem lệnh chạy và cách tái tạo hai hình](../EXPERIMENT_GUIDE.md)

## 3. So sánh các cấu hình khác

Trong nhóm thay đổi từng tham số, chọn dòng `baseline` làm mốc. Cấu hình này có M = 8, K = 32, chiều lịch sử mỗi tile là 32, cache chung 4 KiB, bộ đệm cục bộ 8 KiB và một PE với một lane cho mỗi loại phép toán. Các dòng dưới đây đều dùng 200 bước thời gian.

| Cấu hình | Load | Compute tile | Store | DRAM đọc (MB) | DRAM ghi (MB) | Bước PE |
|---|---:|---:|---:|---:|---:|---:|
| `baseline` | 120.360 | 61.136 | 56.912 | 11,633864 | 0,867976 | 10.521.600 |
| `m4` | 236.808 | 119.360 | 110.912 | 11,606984 | 0,841864 | 10.521.600 |
| `m32` | 42.136 | 22.024 | 20.312 | 11,791048 | 0,921224 | 10.521.600 |
| `is` | 92.448 | 61.136 | 56.912 | 17,629128 | 0,973768 | 10.521.600 |
| `pe4` | 120.360 | 61.136 | 56.912 | 11,633864 | 0,867976 | 662.400 |

**Tile lớn hơn giảm số lượt gọi.** Khi tăng M từ 4 lên 32, mỗi lần nạp phục vụ nhiều đầu ra hơn. Số lượt load giảm từ 236.808 xuống 42.136. Lượng đọc DRAM lại tăng nhẹ vì còn phụ thuộc dữ liệu nào vẫn nằm trong cache.

**Giữ input có thể làm tăng lưu lượng DRAM.** Với `is`, việc tái sử dụng input giúp giảm số lượt load. Thứ tự đọc trọng số thay đổi khiến lượng đọc DRAM tăng trong cấu hình cache 4 KiB.

**Tăng số PE thay đổi lịch tính.** Cấu hình `pe4` dùng mảng 4 × 4. Số bước PE giảm trong khi số lượt truyền dữ liệu giữ nguyên. Mô hình chưa tính độ trễ đường ống, tranh chấp tài nguyên và băng thông phần cứng.

## Ý nghĩa kết quả kiểm tra

- Có 62 cấu hình ở 200 bước và 4 cấu hình ở 1, 10, 50, 100 bước. Mỗi cấu hình ngắn dùng phần đầu của cùng mẫu.
- Tổng cộng có 23.826.702 lần so sánh giá trị qua các cấu hình. Trong đó mỗi lần chạy 200 bước đối chiếu 249.400 đầu ra và 130.600 điện thế neuron.
- Trong bảng đã kiểm chứng, `mismatches` bằng 0. Khi chạy lại, đọc `status` của `verification.json` trước. Nếu lỗi so sánh, xem số dòng lệch của cấu hình lỗi và `failures[0].first_mismatch`. Giá trị `null` cho biết chưa có phép so sánh hoàn chỉnh hoặc lỗi khác. Trình kiểm chứng còn dựng lại hoạt động cache, lưu trữ cục bộ và lịch PE từ trace. Chỉ các cấu hình vượt qua toàn bộ kiểm tra mới nhận `PASS`.
- `load_calls`, `compute_tile_calls` và `write_calls` được đếm theo khối. Số lượt đọc, ghi từng phần tử nằm ở `element_read_calls` và `element_write_calls`. Không cộng hai mức này với nhau.
- 1 MB bằng 1.000.000 byte. 1 KiB bằng 1.024 byte. `pe_utilization` nằm trong khoảng từ 0 đến 1.

Xem [hướng dẫn thực nghiệm](../EXPERIMENT_GUIDE.md) để kiểm tra từng op và vẽ lại biểu đồ.
