# Hướng dẫn dùng bộ code (tiếng Việt)

## 1. Bắt đầu từ đâu
1. `pip install -r requirements.txt`, rồi `python run_all.py` (khoảng 3 phút).
2. Mở `docs/PROBLEM_FLOW.md`: chuỗi 16 vấn đề kèm số liệu thật (file tự sinh). Đây là xương sống cho paper và slide.
3. Đọc `docs/PRESENTATION_10MIN.md` (kịch bản 10 phút) và `docs/PAPER_OUTLINE.md` (dàn ý paper).

## 2. Logic giảng viên muốn và code đáp ứng thế nào
Chuỗi giải quyết vấn đề: mỗi bước có **Vấn đề, Cách tiếp cận, Phát hiện, Vấn đề mới**. Bốn phần visualisation bắt buộc đều có:

| Phần bắt buộc | Stage | Hình |
|---|---|---|
| Data profiling and preparation | S01 | 00, 00b |
| EDA | S02-S04, S14 | 01-05, 20 |
| Technique diagram / architecture | S16 | 18, 19, 23 (và 21: cây thay thế) |
| Results, findings, model validation | S05-S13, S15 | 06-17, 22 |

## 3. Chuỗi vấn đề (rút gọn)
| # | Vấn đề | Điều tìm được | Dẫn tới |
|---|---|---|---|
| S01 | Dữ liệu đủ không? | 9.994 dòng sạch; có Profit/Discount/Quantity; không có Returns | Lỗ là gì? |
| S02 | Lỗ lớn đến đâu? | 18,7% dòng lỗ; tổng lỗ 156 nghìn USD = 35% lãi gộp | Yếu tố nào đi cùng? |
| S03 | Yếu tố nào đi cùng lỗ? | Chiết khấu trên 20%: 97% lỗ; Central lỗ 32%, West 10% (vì Central chiết khấu nhiều) | Vì sao? |
| S04 | Cơ chế? | Lỗ <=> Discount > biên niêm yết của sản phẩm (khớp ~100%); biên cố định theo sản phẩm | Nếu là quy luật, ML để làm gì? |
| S05 | Đánh giá không rò rỉ thế nào? | Chia theo Order ID; rò rỉ cố ý làm AUC = 1,000 | Mô hình nào tốt nhất? |
| S06 | So sánh mô hình | RF 0,986; LogReg 0,985; Tree 0,980; luật tra biên 0,999 | Khác biệt có thật không? |
| S07 | Có ý nghĩa không? | RF hơn LogReg +0,0016 (CI không chứa 0); RF kém luật tra biên -0,0127 | Phụ thuộc Discount bao nhiêu? |
| S08 | Bỏ Discount? | RF 0,877 so với LogReg 0,847; vùng chiết khấu 0-20%: RF 0,915, luật 0,956 | Sản phẩm mới? |
| S09 | Cold-start | RF 0,982; LogReg 0,984; luật 0,977 | Mô hình dựa vào gì? |
| S10 | Giải thích | Discount 0,236 >> Sub-Category 0,036; ma trận rủi ro | Sai ở đâu? |
| S11 | Phân tích lỗi | Bỏ sót 22% dòng lỗ (9% USD lỗ); lỗi nằm sát điểm hòa vốn | Ngưỡng nào đáng tiền? |
| S12 | Giá trị USD | Ngưỡng 0,40: +145 nghìn USD; trần 20%: +135 nghìn; luật tra biên: +155 nghìn | Bền theo thời gian? |
| S13 | Theo thời gian | Huấn luyện 2014-2016, kiểm tra 2017: RF 0,987 | Sửa ô nào trước? |
| S14 | Bản đồ rò rỉ | 5/29 ô gây 50% lỗ, 11 ô gây 80%; lớn nhất: Binders @80% (21,9 nghìn USD), Machines @70% (19,6 nghìn); Texas gây 24% tổng lỗ | Biến thành quy tắc? |
| S15 | Cây thay thế và bảng trần | Cây độ sâu 3 tái tạo RF với R² 0,91; 2017: trần theo sub-category bắt 92% lỗ, bỏ lỡ 0,7% lãi; trần phẳng 20% bắt 89%; RF bắt 92% | Đóng gói |
| S16-S17 | Hình khái niệm, xuất Power BI | - | - |

## 4. Những điều phải nói thẳng khi viết paper và bảo vệ
1. **Lỗ gần như là phép tính số học**: chiết khấu vượt biên sản phẩm thì lỗ. "Root cause" thực chất là chính sách chiết khấu vượt biên, tập trung ở vài ô (Binders và Machines ở chiết khấu 70-80%, Furniture/Storage ở khoảng 20-30%).
2. **RF không hơn các phương án đơn giản trong tình huống thực tế**: sản phẩm đã có lịch sử thì luật tra biên (AUC 0,999) hơn RF có ý nghĩa; sản phẩm mới thì RF, LogReg và luật ngang nhau. RF có lợi khi bỏ Discount (0,877 so với 0,847) và cho xác suất hiệu chỉnh tốt (Brier 0,035). Quy tắc theo sub-category (S15) chỉ hơn trần phẳng 20% một chút: nên nói đây là kết quả thực dụng chứ không phải đột phá.
3. **Giá trị USD là ước lượng cận trên**: giả định dòng bị gắn cờ không được bán, bỏ qua ảnh hưởng nhu cầu.
4. **Ma trận rủi ro của RF lệch ở các ô dữ liệu thưa** (chiết khấu 30-40% ở Office Supplies); ở đó tin bảng quan sát được.
5. **Importance và quy tắc không phải nhân quả.** Một cửa hàng, không có Returns và tồn kho, tham số RF chưa tinh chỉnh.
6. **Số cũ cần bỏ:** "bỏ Discount: RF 0,919 so với LogReg 0,863" (bản đầu) bị sai vì Sales làm lộ Discount. `KE_HOACH_TONG_HOP.md` cũ đã lỗi thời.

## 5. Contribution - Method - Evidence (khung theo slide)
| Đóng góp | Phương pháp | Bằng chứng |
|---|---|---|
| C1. Lỗ tập trung ở ít ô; nguyên nhân là chiết khấu vượt biên sản phẩm | S03, S04, S14 | Fig 02-05, 20 |
| C2. RF dự đoán lỗ tốt nhưng không vượt luật đơn giản/LogReg ở các tình huống thực tế | S06, S07, S09 | Fig 07, 10, 12 |
| C3. Khi bỏ Discount, RF hơn LogReg | S08 | Fig 11 |
| C4. Rừng được "dịch" thành cây nông và bảng trần chiết khấu, kiểm tra trên 2017 | S15 | Fig 21, 22 |

## 6. Việc của bạn
1. Chạy lại trên máy bạn; xem từng hình; đọc từng stage và tự giải thích được (giảng viên chấm cả phần bảo vệ).
2. Điền ngày tải dữ liệu vào `README.md`.
3. **Power BI** (dùng bảng trong `powerbi/`): trang 1: thẻ KPI (Sales, Profit, Margin, Loss Rate), cột Loss Rate theo DiscountBand, lợi nhuận theo Sub-Category, ma trận Region x Category, lợi nhuận theo tháng, slicer Year/Region/Segment. Trang 2 (bản đồ rò rỉ): lỗ theo Sub-Category x Discount và theo State; trang 3: bảng trần chiết khấu (`s15_guardrail_caps.csv`).
4. Viết paper theo `docs/PAPER_OUTLINE.md`; làm slide theo `docs/PRESENTATION_10MIN.md`.
