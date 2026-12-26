# Hướng dẫn khảo sát và đọc kết quả

## Chạy từ thư mục gốc của dự án

```powershell
python -m pip install -r requirements.txt
python build.py --test
```

Lệnh test build C11 strict, chạy các ví dụ tính tay, golden full model baseline,
kiểm tra cache cũ và bộ DSE smoke. DSE full integration riêng:

```powershell
python tests/check_dse.py --full
```

Mọi báo cáo chỉ được gọi PASS sau khi kiểm tra thực sự. Kết quả kiểm thử DSE nằm
ở `build/dse_test_verification.json`; các log/checkpoint của test ở `build/dse_checks/`.

## Một cấu hình

```powershell
.\estu_sim.exe data 200 --input binary --dataflow is --tile-m 16 --tile-k 32 --history-tile 32 --buffer-kb 4 --local-buffer-kb 8 --pe-rows 4 --pe-cols 4 --mac-lanes 2 --and-lanes 2 --config-id demo_is --stats-dir results/demo_is --checkpoints results/demo_is/checkpoints.csv
```

`tile_m` là số output neuron/feature; `tile_k` là reduction của Dense;
`history_tile` là số token lịch sử trong QK/Attention. Chúng không phải kích thước PE.
PE rows ánh xạ đầu ra, PE columns và lanes ánh xạ reduction.
Lanes hợp lệ 1, 2, 4; rows/cols 1..16. Local capacity không đủ staging tối thiểu
bị từ chối; IS có thể spill partial sum khi staging vừa nhưng toàn vector accumulator không vừa.

Mở `summary.json` trước để xem tham số và tổng số liệu. `--no-trace` tắt ba trace,
không thay output, dataflow, counter hoặc cache state. Nếu dùng `--trace PATH`,
hai trace bổ sung được ghi cùng thư mục với PATH. Checkpoint dùng observer riêng.

## Chạy riêng hai thực nghiệm ở 200 bước

Từ thư mục gốc, chọn **một** trong các lệnh sau. Lệnh cuối thực hiện cả hai nhóm trong cùng một lần chạy.

```powershell
python build.py --study pe-tile
python build.py --study ws-buffer
python build.py --study both
```

Thư mục mặc định lần lượt là `results/study_pe-tile/`, `results/study_ws-buffer/` và `results/study_both/`. Khi đã biên dịch, có thể chạy trực tiếp `python scripts/run_experiments.py --study both --output results/run2`. Không kết hợp `--quick` với `--study` vì hai nhóm cần đủ 200 bước.

| Tham số | Tile và PE | Bộ đệm WS |
|---|---|---|
| PE Array | 8×8, 16×16 | 1×1 |
| Tile M | 8, 16, 32 | 8 |
| Bộ đệm cục bộ | 8 KiB | Từng KiB từ 32 đến 42, thêm 48 và 64 KiB |
| Dataflow | baseline | WS |

Giữ K = H = 32, cache chung 4 KiB và mỗi PE có 1 lane MAC và 1 lane AND. Mỗi nhóm dùng cùng dữ liệu, trọng số và phép đối chiếu như bộ khảo sát đầy đủ.

[studies.py](../scripts/studies.py) khai báo từng nhóm, kiểm tra điều kiện và tính các tỷ lệ. [run_experiments.py](../scripts/run_experiments.py) chạy chương trình C và kiểm tra kết quả. [plot_results.py](../scripts/plot_results.py) đọc các dòng đã vượt kiểm chứng để vẽ hình 20 và 21. Nếu thiếu điểm đo, script bỏ qua hình tương ứng.

Để vẽ lại từ [bảng tổng hợp](benchmarks/summary.csv) có sẵn trong kho, chỉ cần Python và Matplotlib.

```powershell
python scripts/plot_results.py --studies-only --input docs/benchmarks/summary.csv --output results/figures
```

## Cấu hình tổng hợp A–D

Chạy `python build.py --study controlled` để tạo 2 hình 22 và 23. [Điều kiện và kết quả](benchmarks/README.md).

## Quick và full DSE

```powershell
python scripts/run_experiments.py --quick --output results/dse_quick
python scripts/run_experiments.py --full --output results/dse
```

Chế độ nhanh chạy 7 cấu hình ở T = 10. Chế độ đầy đủ chạy 66 cấu hình duy nhất.
Hai nhóm mới dùng lại 4 cấu hình đã có (`pe8`, `pe16`, `ws_local32`, `ws_local64`).
Tổng số cấu hình bằng 47 + 6 + 13 − 4 + 4 (A–D) = 66. Mỗi cấu hình chỉ chạy một lần trong cùng một đợt khảo sát.
Runner không ghi đè kết quả đã tồn tại. Tất cả cấu hình dùng cùng input, weights,
datatype và mạng. T ngắn kiểm tra prefix golden; T=200 kiểm tra đủ 380.000 giá trị.
Các cấu hình không vượt kiểm chứng phải ghi FAIL, không được đưa vào điểm dữ liệu PASS.

## Mở CSV và PNG

- `experiment_results.csv`: một dòng/cấu hình. So các dòng cùng T và cùng tài nguyên
  không thuộc biến khảo sát. Đọc `factor`, tile, shared/local capacity, PE và lanes trước metric.
- `experiment_op_results.csv`: một dòng/cấu hình/op; dùng để biết thay đổi tập trung
  ở Dense, QK hay Attention.
- `op_stats.csv`: operation count, function/tile calls, byte logical/DRAM và PE/local metrics.
- `function_calls.csv`: call từng hàm C; có wrapper/helper lồng nhau, không xem là clock cycles.
- `memory_calls.csv`: call block và element là hai cách quan sát cùng transfer; không cộng bytes hai lần.
- `pe_stats.csv`: steps, dispatches, active/idle slots và utilization (tỷ lệ 0..1).
- `dataflow_stats.csv`, `reuse_stats.csv`: reuse, partial sum và local storage.
- `execution_trace.csv`: shape, datatype, offset và stride của từng load/compute/write.
- `pe_trace.csv`: sự kiện dispatch thực; mỗi dòng tóm các group steps vừa được thực thi.
- `dataflow_trace.csv`: các sự kiện residency/reuse/spill/reload thực tế.

CSV mở bằng VS Code hoặc Excel; PNG mở trực tiếp trong `plots/`.
Trace/checkpoint lớn có thể được nén `.csv.gz`, giải nén bằng 7-Zip hoặc Python gzip;
checker đọc trực tiếp gzip. Binary weights `.bin` xem qua Hex Editor hoặc bản signed decimal
trong `readable_txt/` sau khi chạy `python scripts/dump_readable_txt.py`, không đổi `.bin` thành text để chạy model.

```powershell
python scripts/plot_results.py --input results/dse
```

Biểu đồ đọc CSV đã kiểm chứng, không làm trơn hoặc nội suy. Nếu chỉ chạy quick,
một số nhóm không đủ điểm được ghi rõ, không tự bổ sung điểm chưa chạy.

## Phạm vi số liệu

PE steps chỉ mô tả Dense/QK/Attention trong mô hình issue lý tưởng. Chưa có pipeline,
bandwidth, stall, interconnect, area/power hoặc clock RTL, nên không phải FPGA latency.
Số liệu là trên một fixture chính thức, không phải accuracy toàn dataset.
`pe_reduction_adds` mô tả một phần phép cộng trong mapping; không cộng thêm vào
`kernel_add` để tránh đếm trùng cùng công việc cộng dồn.
