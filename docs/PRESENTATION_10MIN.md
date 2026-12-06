# Kịch bản bảo vệ 10 phút

Nguyên tắc: mỗi slide MỘT thông điệp; nói chậm; không trình bày thuật ngữ nếu không giúp người nghe hiểu. Bốn phần visualisation bắt buộc đều có mặt (cột phải).

| # | Thời gian | Thông điệp một câu | Hình chính | Phần bắt buộc |
|---|---|---|---|---|
| 1 | 0:00-0:40 | 18,7% dòng hàng lỗ; tổng lỗ bằng 35% lãi gộp (156 nghìn USD) | Fig 01 | Mở đầu |
| 2 | 0:40-1:20 | Hai câu hỏi; dữ liệu 9.994 dòng sạch, không có Returns nên bỏ; chỉ dùng biến biết lúc lập kế hoạch | Fig 00 + 00b | **Data profiling and preparation** |
| 3 | 1:20-2:30 | Chiết khấu trên 20% gần như luôn lỗ (97%); chiết khấu 0% không lỗ | Fig 02 + 03 | **EDA** |
| 4 | 2:30-3:30 | Nguyên nhân gốc: chiết khấu vượt biên lợi nhuận của sản phẩm; chỉ 11/29 ô (sub-category x mức chiết khấu) gây 80% tổng lỗ | Fig 05 + 20 | **EDA** |
| 5 | 3:30-5:00 | Random Forest là gì: nhiều cây nông bỏ phiếu; cách xây và cách kiểm tra | Fig 19 + 23 | **Technique diagram** |
| 6 | 5:00-5:40 | Đánh giá không gian lận: chia theo đơn; rò rỉ cố ý làm AUC thành 1,000 | Fig 06 | **Kiểm định** |
| 7 | 5:40-7:00 | RF AUC 0,986, ngang hồi quy logistic; luật tra biên đơn giản còn cao hơn (0,999); khoảng tin cậy xác nhận | Fig 07 + 10 | **Results, validation** |
| 8 | 7:00-7:40 | Sản phẩm mới và khi bỏ Discount: RF không vượt LogReg ở sản phẩm mới, có lợi thế khi bỏ Discount | Fig 12 (+ 11 nếu còn thời gian) | **Validation** |
| 9 | 7:40-9:00 | Biến thành quy tắc: cây nông (R² 0,91 so với RF) và bảng trần chiết khấu; năm 2017: bắt 92% lỗ, bỏ lỡ 0,7% lãi | Fig 21 + 22 | **Findings** |
| 10 | 9:00-10:00 | Kết luận (làm gì ngay: giới hạn chiết khấu theo sub-category, ưu tiên Binders/Machines ở chiết khấu cao và Texas, Ohio, Pennsylvania) và giới hạn | (không hình, hoặc Fig 20) | Kết luận |

**Slide dự phòng (chỉ mở khi bị hỏi):** Fig 08 (ROC, PR, confusion), 09 (calibration), 11, 13 (importance), 14 (ma trận rủi ro), 15 (phân tích lỗi), 16 (giá trị USD), 17 (theo thời gian), 18 (khung nghiên cứu).

**Nếu bị thiếu giờ:** gộp 6 vào 5 (một câu), bỏ 8.

## Câu hỏi giám khảo hay gặp và câu trả lời thẳng
1. *Lỗ chỉ là phép tính (chiết khấu vượt biên), vậy ML để làm gì?* Khi sản phẩm đã có lịch sử, luật tra biên đủ dùng (AUC 0,999). ML có ích khi chưa có lịch sử hoặc không biết chiết khấu, và để cho xác suất hiệu chỉnh. Em báo cáo điều này thay vì giấu.
2. *Vì sao RF không hơn LogReg?* Khi có Discount, bài toán gần như tuyến tính theo ngưỡng; RF chỉ hơn +0,0016 AUC, nhỏ. RF hơn rõ khi bỏ Discount (0,877 so với 0,847).
3. *Làm sao biết không rò rỉ?* Chỉ dùng biến biết lúc lập kế hoạch; chia fold theo đơn; thử rò rỉ cố ý (AUC 1,000) để chứng minh phép kiểm tra có hiệu lực.
4. *Importance có nghĩa là nhân quả?* Không. Chỉ là liên hệ dự báo. Sự khác biệt giữa các vùng nhiều khả năng phản ánh chính sách chiết khấu.
5. *Quy tắc có đáng giá không?* Trên 2017: bắt 92% lỗ USD, bỏ lỡ 0,7% lãi; hơn trần phẳng 20% (89%) nhưng khác biệt nhỏ. Giá trị USD giả định dòng vượt trần không được bán và bỏ qua ảnh hưởng nhu cầu.
6. *Vì sao chọn Random Forest?* Dữ liệu dạng bảng, có biến phân loại và phi tuyến; RF cho xác suất và importance; cây nông làm quy tắc đọc được.
7. *Giới hạn?* Một cửa hàng, không có Returns và tồn kho, không nhân quả, tham số chưa tinh chỉnh.
