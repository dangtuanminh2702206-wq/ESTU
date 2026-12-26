# Ánh xạ tile lên PE Array

`src/pe_array.c` thực hiện phép tính trên dữ liệu thật. Thay đổi PE Array thay đổi cách chia việc trong các vòng lặp này; không chỉ nhân/chia số liệu thống kê sau inference.

## PE, cột và SIMD lane

- Mỗi hàng PE nhận một đầu ra độc lập: neuron Dense, hàng QK, hoặc chiều đầu ra Attention.
- Cột PE chia chiều reduction. Mỗi PE có `mac_lanes_per_pe` cho Dense/Attention và `and_lanes_per_pe` cho QK.
- Trong một bước, chỉ số reduction là `start + column * lanes + lane`. Một nhóm có tối đa `pe_rows * pe_cols * lanes` vị trí.
- Kết quả các lane được cộng trong từng cột; kết quả các cột được cộng lại, rồi cập nhật accumulator đầu ra. Các phép cộng này thực sự nằm trong đường tính C.
- Tất cả giới hạn cuối tile được kiểm tra trước khi truy cập tensor. Hàng/cột/lane ngoài phạm vi không đọc dữ liệu.

Ví dụ `pe_rows=2, pe_cols=2, lanes=2`: một bước xử lý tối đa hai đầu ra, mỗi đầu ra bốn phần tử reduction. Tile hai đầu ra, reduction năm cần hai bước. Bước cuối chỉ dùng hai trên tám vị trí.

Ví dụ đầy đủ hơn: input integer `[1,2,3,4,5]`, ba hàng trọng số `[1,1,1,1,1]`, `[2,2,2,2,2]`, `[-1,-1,-1,-1,-1]`, accumulator ban đầu bằng 0. Đầu ra phải là `[15,30,-15]`. Với array 2×2, hai MAC lane/PE: số nhóm đầu ra là `ceil(3/2)=2`; số nhóm reduction là `ceil(5/4)=2`; tổng cộng bốn bước. Tổng dung lượng lịch là `4×2×2×2=32` vị trí, có 15 cặp hợp lệ và 17 vị trí đuôi idle. Dense integer không bỏ qua số 0, nên active=15. Kết quả vẫn là `[15,30,-15]` khi đổi kích thước array/lane.

`pe_compute_steps` là số bước đồng bộ lý tưởng trong phép ánh xạ này. Đây không phải chu kỳ FPGA đã đo: chưa có pipeline, tần số, độ trễ SRAM, tranh chấp cổng, NoC hoặc mô hình chồng lấp load/compute/store.

## Đếm phép toán và vị trí hoạt động

Các counter phép toán đã thực hiện giữ nguyên định nghĩa cũ:

| Khối | Mỗi cặp hợp lệ |
|---|---|
| Dense spike | Input khác không: một cộng trọng số; input bằng không: bỏ qua. |
| Dense integer | Một nhân và một cộng, kể cả operand bằng không. |
| QK | Một AND và một cộng, kể cả kết quả AND bằng không. `popcount16` chỉ mô tả mỗi hàng đủ 16 bit, không cộng thêm vào tổng AND/add. |
| Attention | Value khác không: một nhân và một cộng; value bằng không: bỏ qua. Score bằng không không kích hoạt bỏ qua. |

`pe_potential_ops` đếm cặp tensor hợp lệ trước khi bỏ qua số không. `pe_active_slots` đếm cặp thực sự tính. `pe_skipped_zero` đếm cặp bỏ qua. `pe_idle_slots` gồm vị trí đuôi và vị trí bỏ qua số không. Bỏ qua số không không nén lịch bước trong mô hình này.

`pe_reduction_adds` đếm các phép cộng gộp lane/cột trong đường tính: với một đầu ra có `n` vị trí hoạt động trong một bước, số cộng gộp là `max(n-1,0)`. Counter này mô tả cấu trúc thực hiện, tách khỏi số cộng hữu ích của thuật toán. Không cộng máy móc counter này vào `add`: phần lớn chúng đang thực hiện chính phép cộng dồn đã được mô tả bởi counter hữu ích. Không có giả định phép cộng gộp được thực hiện miễn phí hay trong cùng một chu kỳ phần cứng.

## Truyền dữ liệu giữa local buffer và PE

Mô hình hiện tại dùng unicast: mỗi cặp output/reduction hợp lệ nhận cả hai operand. Chưa có multicast/broadcast giữa PE. Những operand có thể làm phép tính bị bỏ qua vẫn được đưa tới PE để kiểm tra điều kiện. Vì vậy thay đổi kích thước PE Array tự nó không giảm số byte operand giao tới PE.

| Khối | Operand vào PE/cặp | Accumulator vào PE/dispatch | Kết quả ra PE/dispatch |
|---|---:|---:|---:|
| Dense spike | 2 byte | 4 byte/đầu ra | 4 byte/đầu ra |
| Dense integer | 3 byte | 4 byte/đầu ra | 4 byte/đầu ra |
| QK | 2 byte | 0: bắt đầu từ hằng số 0 | 1 byte/đầu ra |
| Attention | 2 byte | 4 byte/đầu ra | 4 byte/đầu ra |

Accumulator được giữ trong phép dispatch qua toàn bộ các bước reduction. Các giá trị accumulator không được ghi ngược vào local buffer sau từng bước PE. Dense/Attention có thể tiếp tục cộng dồn từ dispatch trước; QK tạo output mới. Scratch và bộ nhớ local để giữ tensor thuộc dataflow; các biến C để mô phỏng thanh ghi PE không được coi là SRAM local tensor.

`buffer_to_pe_bytes` và `pe_to_buffer_bytes` chỉ đo ranh giới local buffer ↔ PE. PE cộng tương ứng vào `local_read_bytes` và `local_write_bytes`. Runtime còn cộng vào counter local khi chuyển tensor qua ranh giới shared cache ↔ local buffer; vì vậy local read/write toàn cục gồm hoạt động ở cả hai phía của local buffer. Không gộp tất cả số byte này thành DRAM traffic.

## Trace

`pe_trace.csv` có một dòng cho mỗi API dispatch, xuất ngay sau khi dispatch thực hiện xong. Các số liệu dòng là tổng các sự kiện thật trong vòng lặp PE; không tạo lại từ báo cáo tổng cuối chương trình. `tile` nối với chỉ số compute event trong execution trace. `output_start=0` và `reduction_start=0` là tọa độ tương đối trong tile, không phải tọa độ toàn tensor.

Các trường gồm cấu hình/dataflow, timestep/operation/head/tile, loại phép tính, hình dạng tile, kích thước PE và lane, active/idle/potential/skipped, số bước, byte truyền hai chiều và số cộng reduction. Trace gọn theo dispatch tránh hàng triệu dòng cho cấu hình PE 1×1; vẫn kiểm tra được tổng bước, vị trí và byte từ hình dạng tile cùng operand tham chiếu.

`tests/test_pe_array.c` kiểm tra phép tính bằng tay, accumulator đầu vào, đuôi reduction, 13 đầu ra trên array 16 hàng, SIMD 1/2/4, AND lanes, điều kiện bỏ qua số không và trace theo dispatch.

## Đọc tỷ lệ hoạt động

Tỷ lệ hoạt động bằng tổng số vị trí thực hiện phép tính chia cho tổng vị trí đã cấp trên tất cả các tile. Dense integer và QK vẫn có thể tính ra 0. Dense spike bỏ phép cộng khi đầu vào không phát xung, còn Attention bỏ phép nhân và cộng khi V bằng 0. Vị trí bị bỏ qua và vị trí ngoài biên đều thuộc nhóm nhàn rỗi.

Lịch PE gồm Dense, QK và Attention. Với PE 16×16, K = H = 32 và mỗi PE có một lane mỗi loại, tăng M từ 8 lên 16 giảm 46,56% số bước cấp việc. LIF, cộng nhánh, giải mã và thời gian chờ bộ nhớ nằm ngoài chỉ số này.
