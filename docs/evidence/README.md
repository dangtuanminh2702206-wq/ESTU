# Đối chiếu kết quả ESTU

Mã C11 chạy trên Windows với GCC 15.2.0 và Python 3.13.16. Cả 66 cấu hình dùng cùng mẫu và bộ trọng số. Có 62 lần chạy 200 bước và bốn lần chạy 1, 10, 50, 100 bước. Số lượt so sánh là 23.826.702. Tất cả đều khớp. Dữ liệu này chỉ kiểm chứng suy luận trên mẫu đã chọn.

## Kiểm chứng đầu ra

- [Kết quả kiểm thử](checks/test_results.txt) ghi 44 dòng PASS từ các kiểm tra và nhóm kiểm tra của build.py.
- [Kết quả 200 bước](checks/verification_summary.json) tách 249.400 đầu ra của ESTU và 130.600 điện thế do Python tính. [Phép thử đơn vị](checks/unit_tests.txt) gồm cả hai ngưỡng vi mã và phép thử dùng lại một địa chỉ có dữ liệu thay đổi.
- [Kiểm tra đầu vào](checks/integration_tests.txt) bao gồm tệp raw, binary và việc lựa chọn nguồn.
- [Tổng hợp 66 cấu hình](run66/verification.json) ghi trạng thái, mã băm và số giá trị đã so sánh. Trường archives và golden_archive mô tả tệp tạo khi chạy đầy đủ. Gói GitHub chỉ kèm các trích đoạn cần cho báo cáo.

## Dữ liệu của Chương 4 và Chương 5

| Nội dung | Tệp |
|---|---|
| 66 cấu hình và số liệu theo từng op | [Theo cấu hình](run66/experiment_results.csv) và [theo op](run66/experiment_op_results.csv) |
| Ví dụ neuron 0 và 11 | [Đầu ra và điện thế op0 ở bước 0](run62/baseline/op0_t0.csv) |
| Bốn sự kiện của tile đầu tiên | [Nạp đầu vào, nạp trọng số, tính và ghi](run62/baseline/tile_op0.csv) |
| 13 lớp theo từng bước | [output.csv](run62/baseline/output.csv) |
| Bộ đếm chuẩn | [summary.json](run62/baseline/summary.json), [hàm](run62/baseline/function_calls.csv), [bộ nhớ](run62/baseline/memory_calls.csv) |
| Số byte theo tensor | Số liệu theo tensor của đợt gốc nằm trong `run62/`. Ví dụ [IS](run62/is/dram_traffic.csv) và [WS ở 40 KiB](run62/ws_local40/dram_traffic.csv) |
| Tổng trung gian ở op22 | [1 KiB](run62/is_spill1/op_stats.csv) và [2 KiB](run62/is_spill2/op_stats.csv) |
| Thực nghiệm A–D | [Bảng so sánh](../benchmarks/controlled.csv), [summary cấu hình D](run66/fixed_d/summary.json) và [DRAM theo tensor](run66/fixed_d/dram_traffic.csv) |
| Kết quả PE và WS | [Bảng rút gọn, bốn biểu đồ và cách đọc](../benchmarks/README.md) |

## Chạy lại từ thư mục chứa build.py

```powershell
python -m pip install -r requirements.txt
python build.py --test
.\build\estu_sim.exe data 200 --input binary --no-trace
python build.py --experiments --jobs 3 --results-dir results/final66
```

Dùng thư mục mới cho lần tiếp theo. Thư mục kết quả đầy đủ bao gồm 23 hình, các CSV và nhật ký nén. So sánh các cấu hình theo config_id. Thời gian CPU và mã băm chương trình có thể khác theo máy và phiên bản trình biên dịch.

## Nguồn

[ESTU, phiên bản 68f4a04b](https://github.com/EOLAB-2025/ESTU/tree/68f4a04b1548ec64d318ba5e21f85bb7bec03d2a/Main_ESTU). Xem [mô tả dữ liệu chuẩn](../../tests/data/README.md) và [giấy phép của repo gốc](../../LICENSE_ESTU.txt).
