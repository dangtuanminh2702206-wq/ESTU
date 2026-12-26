# Golden fixture

Nguồn: EOLAB-2025/ESTU, commit `68f4a04b1548ec64d318ba5e21f85bb7bec03d2a`,
`Main_ESTU/scripts/Python/data/golden_txns.json`.

`golden_official.csv` chứa 249.400 scalar output của op0..25 cho 200 timesteps.
Các transaction gốc được chuẩn hóa thành `t,op,kind,head,index,valid_length,dtype,value`.
Không chứa potential tự tạo hoặc output từ C. Potential kỳ vọng được tính riêng trong `../reference.py`.

SHA256 CSV: `a6c906a18778322e1d8d5223ced13e14ab3fb164734bdfbaf155ab1615c72315`.
License của repository upstream được giữ tại `LICENSE_ESTU.txt`.

## Kiểm tra hồi quy của cấu hình chuẩn

`baseline.json` lưu 46 chỉ số của bản C đối chiếu trước khi bổ sung các chiến lược
thực thi cùng SHA-256 của `output.csv` và `checkpoints.csv`. Khi so sánh, trình kiểm
thử đổi CRLF thành LF để dùng được trên Windows và Linux. Thời gian chạy CPU và
kích thước vùng làm việc phụ thuộc bản dựng nên được loại khỏi phép so sánh.

Mốc này kiểm tra tính ổn định của bản C. Nguồn xác minh kết quả mạng là dữ liệu
của tác giả và phép tính độc lập trong [reference.py](../reference.py).
