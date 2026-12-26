# ESTU · Mô phỏng suy luận bằng C11

Chương trình thực hiện 26 phép xử lý của ESTU theo từng bước thời gian. Với cùng dữ liệu và trọng số, người dùng có thể thay đổi kích thước tile, cách giữ dữ liệu trong bộ đệm và số phần tử xử lý (PE), rồi so sánh số lần tính toán và lượng dữ liệu truyền.

**Luồng suy luận**

32 spike đầu vào → embedding 64 → attention 4 head × 16 → MLP 128 → 13 đầu ra. Mỗi mẫu có tối đa 200 bước thời gian.

[Kết quả kiểm chứng và dữ liệu dùng trong báo cáo](docs/evidence/README.md) · [Bảng 66 cấu hình](docs/evidence/run66/experiment_results.csv) · [Kết quả theo từng op](docs/evidence/run66/experiment_op_results.csv)

## 1. Chạy thử

Cần GCC hỗ trợ C11 và Python 3.10 trở lên trong `PATH`. Bộ trọng số và dữ liệu kiểm thử có sẵn trong kho. Từ thư mục chứa `build.py`, mở PowerShell và chạy

```powershell
python build.py --test
.\build\estu_sim.exe data 200 --input binary --no-trace
```

Trên Linux dùng `python3 build.py --test` và `./build/estu_sim data 200 --input binary --no-trace`. Trong VS Code, mở cả thư mục dự án. `Ctrl+Shift+B` biên dịch chương trình. Trong **Terminal → Run Task**, chọn **ESTU: test** hoặc **ESTU: run 200 timesteps**.

Với dữ liệu đi kèm, số spike theo thứ tự lớp 0 đến 12 là

```text
[0, 2, 0, 0, 4, 0, 4, 0, 0, 2, 0, 1, 0]
```

**Kết quả là lớp 4.** Lớp 4 và lớp 6 cùng có 4 spike. Hàm `estu_predict()` giữ chỉ số nhỏ hơn khi hai tổng bằng nhau.

- `results/output.csv` có một hàng cho mỗi bước thời gian. Cộng mỗi cột để kiểm tra dãy số trên.
- `results/summary.json` chứa tổng số phép toán, lượt gọi hàm và lưu lượng bộ nhớ. `results/op_stats.csv` tách các số đo theo op.
- Bỏ `--no-trace` khi cần xem từng lượt load, compute, store. Dùng `--stats-dir results/demo` để ghi vào thư mục riêng. Chạy lại cùng thư mục có thể thay thế báo cáo cũ.
- `python build.py --test` ghi kết quả kiểm thử vào `build/`. Xem `build/pipeline/verification_summary.json` và `build/dse_test_verification.json`.

## 2. Chọn dữ liệu đầu vào

| Tham số | Nguồn | Cách xử lý |
|---|---|---|
| `--input binary` | `data/input_spikes.bin` | Đọc trực tiếp 200 × 32 giá trị 0 hoặc 1. |
| `--input raw` | `readable_txt/raw_input.txt` | Lượng tử hóa 16 kênh rồi mã hóa delta thành 32 spike. |
| `--input auto` (mặc định) | Ưu tiên raw | Khi thiếu tệp raw, chương trình đọc binary. |
| `--raw path/to/sample.txt` | Tệp do người dùng chọn | Mỗi dòng ứng với một bước và chứa đúng 16 số hữu hạn, phân tách bằng khoảng trắng hoặc tab. |

Chế độ `auto` in nguồn thực sự được chọn. Tệp raw mặc định nằm ở `../readable_txt/raw_input.txt` tính từ thư mục dữ liệu. Hai thư mục dữ liệu cùng cấp có thể dùng chung tệp raw. Khi thay riêng `input_spikes.bin`, hãy chỉ định `--input binary`. Nếu raw tồn tại nhưng sai định dạng, chương trình báo lỗi ở dòng tương ứng. Với T bước, chương trình chỉ đọc T dòng đầu.

Trọng số nằm trong `data/weights_*.bin`, hệ số trong `data/layer_scales.bin`. Để đọc trọng số ở dạng số có dấu, chạy `python scripts/dump_readable_txt.py` rồi mở `readable_txt/weight_Q.txt`. VS Code cũng có thể mở trực tiếp tệp nhị phân bằng Hex Editor.

Nếu cần xuất lại dữ liệu từ checkpoint gốc, xem `python scripts/export_weights.py --help`. Công cụ này cần NumPy, PyTorch hỗ trợ `weights_only=True` và tệp gốc từ tác giả. Thư mục mặc định là `build/exported_data/`. Chương trình suy luận và bộ kiểm thử dùng trực tiếp các tệp có sẵn trong `data/`.

## 3. Hiểu và kiểm tra mô hình

Bắt đầu từ [hướng dẫn đọc mã](docs/CODE_GUIDE.md) và [bảng kích thước của 26 op](docs/MODEL_CONTRACT.csv).

| Thư mục | Nội dung |
|---|---|
| [src/](src) | Chương trình chính, mô hình, toán tử, bộ nhớ, PE và thống kê |
| [include/](include) | Giao diện C, cấu hình và kiểu dữ liệu |
| [data/](data) và [readable_txt/](readable_txt) | Trọng số, hệ số, spike và mẫu tín hiệu thô |
| [tests/](tests) | Kiểm thử C, mô hình đối chiếu Python và dữ liệu chuẩn |
| [scripts/](scripts) | Chuyển đổi dữ liệu, chạy khảo sát và vẽ biểu đồ |
| [docs/](docs) | Thiết kế, quy ước đếm và kết quả khảo sát |

Với 200 bước, bộ kiểm thử đối chiếu **249.400 giá trị đầu ra** do tác giả cung cấp và **130.600 điện thế neuron** do Python tính độc lập. Bộ kiểm thử cũng kiểm tra việc đọc/ghi qua cache, dữ liệu cục bộ và phân công phép tính cho PE.

```powershell
python build.py --sanitize --test
python tests/check_dse.py --full
```

Lệnh đầu bổ sung kiểm tra dịch bit và tràn số nguyên có dấu. Lệnh sau kiểm tra 7 trường hợp chuyên biệt ở 200 bước, bao gồm tile lẻ và bộ đệm nhỏ. Chạy Python ở chế độ thông thường để các câu lệnh `assert` có hiệu lực.

### Hai ngưỡng cần phân biệt

Trong repo gốc, `Main_ESTU/scripts/Python/InstructionGenerator/instr_mem.txt` lưu ngưỡng 3820 cho op20 và 4610 cho op22. Notebook chuyển sang số nguyên bằng cách bỏ phần lẻ, lần lượt được 3819 và 4609. Mô hình C làm tròn theo vi mã. Mô hình Python trong `tests/reference.py` dùng cùng quy tắc. Mẫu 200 bước cho cùng đầu ra theo cả hai cách, nên `tests/test_core.c` kiểm tra thêm điện thế ngay dưới và tại mỗi ngưỡng. Phần cứng ESTU dùng điện thế 20 bit. Mô hình số nguyên dùng int16 và int32, vì vậy đối chiếu trên một mẫu chưa xác nhận tương đương toàn bộ RTL.

## 4. Khảo sát 66 cấu hình

[Bốn cấu hình A–D](docs/benchmarks/README.md) dùng cùng PE Array 16×16 và cùng dung lượng bộ nhớ. Từ A đến D, số bước PE giảm 46,56% và tổng lưu lượng DRAM giảm 66,41%. Kết quả áp dụng cho một mẫu tham chiếu trên mô hình phần mềm.

Chạy riêng A–D bằng `python build.py --study controlled`. [Bảng kết quả](docs/benchmarks/controlled.csv) · [DRAM và bước PE](docs/benchmarks/22_controlled_dram_steps.png) · [Số lần gọi và tỷ lệ sử dụng PE](docs/benchmarks/23_controlled_calls_utilization.png)

Hai khảo sát còn lại tìm hiểu cách chọn kích thước tile cho PE Array và dung lượng bộ đệm khi giữ trọng số cục bộ (Weight Stationary, WS).

| Thực nghiệm | Phạm vi | Kết quả trên mẫu 200 bước |
|---|---|---|
| [Tile M và mức sử dụng PE](docs/benchmarks/20_pe_tile_utilization.png) | PE 8×8 và 16×16, M bằng 8, 16 hoặc 32 | Trên PE 16×16, tăng M từ 8 lên 16 giúp giảm 46,56% số bước PE. |
| [Bộ đệm cục bộ của WS](docs/benchmarks/21_ws_buffer_threshold.png) | 13 mức từ 32 đến 64 KiB | 39 KiB bắt đầu có tái sử dụng. 40 KiB đạt cùng lưu lượng DRAM với 64 KiB. |

Để chạy riêng hai thực nghiệm từ mã nguồn, cài Matplotlib rồi chạy

```powershell
python -m pip install -r requirements.txt
python build.py --study both
```

Lệnh này biên dịch mô hình C, kiểm tra 19 cấu hình ở 200 bước và lưu hai hình trong `results/study_both/plots/`. VS Code có tác vụ **ESTU: Tile x PE + WS (T=200)** cho cùng hai thực nghiệm.

| Mục đích | Lệnh | Thư mục mặc định |
|---|---|---|
| Chạy thử 7 cấu hình ở 10 bước | `python build.py --experiments --quick` | `results/dse_quick/` |
| Chạy đủ 66 cấu hình và vẽ 23 hình | `python build.py --experiments --jobs 2` | `results/dse/` |
| Vẽ lại 4 hình từ CSV có sẵn | `python scripts/plot_results.py --studies-only --input docs/benchmarks/summary.csv --output results/figures` | `results/figures/` theo lệnh |

Nếu thư mục khảo sát đã có dữ liệu, thêm `--results-dir results/run2` vào lệnh `build.py` để giữ lần chạy trước. Mặc định các cấu hình chạy lần lượt. Tùy chọn `--jobs` cho phép chạy song song.

Xem [bảng số liệu](docs/benchmarks/summary.csv) và [phân tích hai thực nghiệm](docs/benchmarks/README.md). Khi chạy lại, kiểm tra trạng thái trong `verification.json` trước khi đọc `REPORT.md` và `experiment_results.csv`.

- [Quy ước đếm phép toán](docs/COUNTING_RULES.md) và [mô hình DRAM – cache](docs/MEMORY_MODEL.md)
- [Các chiến lược IS, WS, OS](docs/DATAFLOW_STRATEGIES.md) và [ánh xạ PE Array](docs/PE_MAPPING.md)
- [Hướng dẫn thực nghiệm](docs/EXPERIMENT_GUIDE.md) và [giả định phần cứng](docs/HARDWARE_MODEL.md)

### Đọc trạng thái kiểm chứng

Đọc `status` của `verification.json` trước. Với `PASS`, số dòng sai là 0. Nếu so sánh checkpoint thất bại, `mismatches` đếm số dòng khác theo vị trí trong cấu hình báo lỗi, kể cả dòng thừa hoặc thiếu. Xem `failures[0].config_id`, `compared_rows` và `first_mismatch` trong bản ghi lỗi. Trường `mismatches` bằng `null` trong lúc chạy hoặc khi lỗi xảy ra ở bước khác. Hàng dữ liệu đầu tiên được đánh số 1, không tính tiêu đề. Bảng tổng hợp chỉ nhận các cấu hình đã qua kiểm chứng.

## 5. Nguồn và giới hạn

Mạng, dữ liệu mẫu, trọng số và đầu ra tham chiếu dựa trên [EOLAB-2025/ESTU, Main_ESTU](https://github.com/EOLAB-2025/ESTU/tree/68f4a04b1548ec64d318ba5e21f85bb7bec03d2a/Main_ESTU). Xem [nguồn dữ liệu kiểm thử](tests/data/README.md) và [giấy phép của tác giả](LICENSE_ESTU.txt).

Kết quả mô tả một mẫu đầu vào. Lưu lượng DRAM đến từ mô phỏng cache phần mềm. Số bước PE mô tả lịch tính toán lý tưởng. Để kết luận về độ chính xác trên tập dữ liệu, tốc độ hay công suất FPGA cần có các phép đo riêng.
