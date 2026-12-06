# Problem flow: từ câu hỏi đến kết luận

File này TỰ SINH bởi `run_all.py` (số liệu lấy trực tiếp từ kết quả chạy).

## Chuỗi vấn đề

| # | Vấn đề | Phát hiện | Vấn đề mới nảy sinh |
|---|---|---|---|
| S01 | Dữ liệu có đủ biến để trả lời RQ không (Profit, Discount, Quantity, Returns)? | 9,994 dòng, 5,009 đơn, 1,862 sản phẩm, 2014-01-03 đến 2017-12-30; thiếu 0 giá trị, trùng 0 dòng. Có Profit/Discount/Quantity; KHÔNG có Returns nên phần trả hàng bị loại khỏi phạm vi. | Thế nào là một giao dịch 'lỗ', và quy mô của vấn đề lớn đến đâu? |
| S02 | Thế nào là 'lỗ' và nó nghiêm trọng đến mức nào? | 18.7% dòng lỗ (1,871 dòng); tổng lỗ gộp 156,131 USD so với tổng lãi gộp 442,528 USD (35%). 3 sub-category lỗ nhiều nhất (Binders, Tables, Machines) chiếm 65% tổng lỗ. | Những yếu tố nào đi kèm với các dòng lỗ này? (khám phá từng yếu tố) |
| S03 | Yếu tố nào (chiết khấu, sub-category, vùng, phân khúc, hình thức giao hàng) đi cùng với lỗ? | Chiết khấu = 0%: 0% lỗ; chiết khấu > 20%: 97% lỗ. Độ chênh tỷ lệ lỗ giữa mức cao nhất và thấp nhất: Region 22 điểm %, Category 19, Ship Mode 4, Segment 2. Vùng chênh lớn (Central 32% so với West 10%) đi cùng chính sách chiết khấu: tỷ lệ dòng chiết khấu > 20% là 28% ở Central so với 4% ở West. | Khác biệt giữa vùng/category là nguyên nhân độc lập hay chỉ phản ánh chiết khấu và biên sản phẩm? Vì sao chiết khấu > 20% gần như luôn gây lỗ? Có cơ chế nào đứng sau (biên lợi nhuận của sản phẩm)? |
| S04 | Vì sao chiết khấu cao gây lỗ? Đó là quy luật hay chỉ là tương quan? | Quy tắc 'Discount > ListMargin' khớp nhãn lỗ ở 100.0% số dòng. Biên gần như cố định theo sản phẩm (99% sản phẩm xuất hiện nhiều lần có độ lệch chuẩn < 1 điểm %). 15% dòng thuộc sản phẩm có biên <= 20%, nên chiết khấu 20% đã đủ xóa lãi. Biên thấp nhất ở Storage, Supplies, Bookcases. | Nếu lỗ gần như là quy luật số học, ML còn cần để làm gì? Cần so sánh RF với một luật tra biên theo sản phẩm, và kiểm chứng trên sản phẩm chưa từng thấy (cold-start). Trước hết phải thiết kế cách đánh giá không bị rò rỉ. |
| S05 | Làm sao đánh giá mô hình công bằng, không để thông tin tương lai hay thông tin của nhãn lọt vào đầu vào? | AUC chia ngẫu nhiên 0.986, chia theo đơn 0.986 (chênh lệch không đáng kể, nhưng vẫn giữ chia theo nhóm để tránh nghi ngờ rò rỉ giữa các dòng cùng đơn); thêm ProfitMargin cố ý làm AUC nhảy lên 1.000, nên các biến sinh từ Profit bị loại khỏi X. | Với cách đánh giá sạch này, mô hình nào dự đoán lỗ tốt nhất: RF, mô hình đơn giản, hay luật tra biên? |
| S06 | RF dự đoán lỗ chính xác đến đâu so với mô hình đơn giản và luật tra biên theo sản phẩm? | AUC: RF 0.986, LogReg 0.985, Tree 0.980, Margin rule 0.999. F1: RF 0.859, Margin rule 0.993. Brier RF 0.035 so với LogReg 0.037. | Các chênh lệch nhỏ này có thật hay chỉ do nhiễu của cách chia dữ liệu? Cần khoảng tin cậy. |
| S07 | RF hơn (hoặc kém) các mô hình khác có thật hay chỉ là nhiễu? | RF - LogReg: +0.0016 [+0.0002, +0.0030], khoảng tin cậy không chứa 0 (có ý nghĩa); RF - Tree: +0.0066 [+0.0042, +0.0096], khoảng tin cậy không chứa 0 (có ý nghĩa); RF - Margin rule: -0.0127 [-0.0147, -0.0109], khoảng tin cậy không chứa 0 (có ý nghĩa) | Discount quyết định phần lớn kết quả. Khi không có Discount (hoặc chỉ ở vùng chiết khấu mơ hồ) thì mô hình còn dự đoán được gì? |
| S08 | Hiệu năng cao có phải chỉ nhờ Discount không? Ở vùng chiết khấu 0-20% (nơi lỗ không hiển nhiên), mô hình còn dự đoán tốt không? | Bỏ Discount: AUC RF 0.877, LogReg 0.847 (so với 0.986/0.985 khi có Discount). Vùng 0-20%: AUC RF 0.915, LogReg 0.881, Margin rule 0.956. | Luật tra biên dùng được vì mọi sản phẩm đã có lịch sử. Với sản phẩm MỚI (chưa có lịch sử) thì sao? |
| S09 | Mô hình có dùng được cho sản phẩm chưa có lịch sử không? Đây mới là lúc ML có lý do tồn tại so với luật tra biên. | Sản phẩm mới: AUC RF 0.982, LogReg 0.984, Margin rule 0.977 (sản phẩm đã biết: RF 0.986, Margin rule 0.999). Mô hình tốt nhất ở kịch bản này: LogReg. | Yếu tố nào mô hình dựa vào, và có thể biến nó thành công cụ sàng lọc kết hợp sản phẩm-chiết khấu? |
| S10 | Yếu tố nào quan trọng nhất (RQ1)? Có biến kết quả thành công cụ hỗ trợ quyết định nhập hàng và khuyến mãi không? | Quan trọng nhất: Discount (0.236), rồi Sub-Category (0.036), Category (0.008); Ship Mode/ShipDays/Region/Segment gần như bằng 0 (khác biệt vùng ở S03 nhiều khả năng phản ánh chính sách chiết khấu hơn là tác động độc lập của vùng). Ma trận rủi ro của RF lệch trung bình 0.162 so với tỷ lệ quan sát được, lệch nhiều nhất ở chiết khấu 40% (0.27), nơi dữ liệu thưa; ở các ô thưa này bảng quan sát được đáng tin hơn RF. Ở chiết khấu 30%, nhóm rủi ro cao nhất: Tables, Bookcases, Chairs. | Mô hình sai ở những dòng nào, và sai lầm đó kinh tế có đáng kể không? |
| S11 | Mô hình sai ở những dòng nào, và sai lầm có đắt không? | Bỏ sót 401 dòng lỗ (21% số dòng lỗ), gắn nhầm 81 dòng lãi. Khoảng cách trung vị tới hòa vốn: 0.090 ở dòng sai so với 0.270 ở dòng đúng. Các dòng lỗ bị bỏ sót chiếm 9% tổng USD lỗ (13,714 USD). | Chọn ngưỡng cảnh báo thế nào để đáng tiền nhất, và so với một quy tắc đơn giản (trần chiết khấu 20%) thì sao? |
| S12 | Dùng điểm rủi ro để sàng lọc (không bán / giảm chiết khấu) thì lợi bao nhiêu, và hơn quy tắc trần chiết khấu 20% không? | Ngưỡng 0,5: gắn cờ 15.5% dòng, bắt 91% USD lỗ, bỏ lỡ 0.3% USD lãi, giá trị ròng 140,886 USD. Ngưỡng tốt nhất 0.40: ròng 144,826 USD. Quy tắc trần 20%: gắn cờ 13.9%, bắt 89% USD lỗ, bỏ lỡ 0.7% USD lãi, ròng 135,376 USD. Margin rule (ngưỡng 0,5): gắn cờ 18.5%, bắt 100%, bỏ lỡ 0.0%, ròng 155,452 USD. | Kết quả có bền theo thời gian không? Mô hình huấn luyện trên quá khứ có dự đoán đúng năm sau không? |
| S13 | Mô hình huấn luyện trên quá khứ có còn đúng với năm sau không? | AUC 2017: RF 0.987, LogReg 0.985, Tree 0.981, Margin rule 0.999. | Vậy cần sửa ô nào trước để lấy lại nhiều lợi nhuận nhất, và có thể diễn đạt thành quy tắc mà quản lý áp dụng được không? |
| S14 | Lỗ tập trung ở những ô nào (Sub-Category x mức chiết khấu) và ở đâu về địa lý, để sửa đúng chỗ trước? | Tổng lỗ gộp 156,131 USD, bằng 35% lãi gộp (442,528 USD) và 55% lãi ròng (286,397 USD). Chỉ 5/29 ô gây 50% tổng lỗ, 11 ô gây 80%, 16 ô gây 90%. Ô lỗ nhất: Binders @80% (21,909 USD), Machines @70% (19,579 USD), Binders @70% (16,601 USD). Bang lỗ nhiều nhất: Texas (24% tổng lỗ), Ohio, Pennsylvania. | Làm sao biến mô hình thành quy tắc ngắn gọn, kiểm tra được, mà quản lý có thể áp dụng, và nó có đáng giá trên dữ liệu tương lai không? |
| S15 | Làm sao biến kết quả Random Forest thành quy tắc ngắn, kiểm tra được, và quy tắc đó có đáng giá trên năm chưa thấy (2017)? | Cây hồi quy độ sâu 3 tái tạo xác suất lỗ của RF với R² = 0.91 (CV theo đơn), AUC so với thực tế 0.956. Năm 2017 (tổng lỗ gộp 53,836 USD): trần phẳng 20% bắt 89% lỗ, bỏ lỡ 0.3% lãi, giá trị ròng 47,570 USD; trần theo Sub-Category bắt 92%, bỏ lỡ 0.7%, ròng 48,613 USD; RF bắt 92%, bỏ lỡ 0.4%, ròng 48,849 USD. | Đóng gói: hình giải thích cho người mới, dữ liệu cho Power BI, và chuỗi vấn đề cho paper/slide. |
| S16 | Làm sao giải thích quy trình và Random Forest cho người chưa biết kỹ thuật này? | Ví dụ minh họa: 26/50 cây bỏ phiếu 'Loss' cho một dòng hàng thật (mô hình rút gọn 3 biến, chỉ để minh họa). | Đóng gói bằng chứng thành bảng dữ liệu cho Power BI, paper và slide. |

## Chi tiết từng bước

### S01. Hiểu dữ liệu và kiểm tra tính khả thi của RQ

- **Vấn đề:** Dữ liệu có đủ biến để trả lời RQ không (Profit, Discount, Quantity, Returns)?
- **Cách tiếp cận:** Rà soát cột, giá trị thiếu, trùng lặp, phạm vi thời gian; đối chiếu với danh sách biến mà RQ cần.
- **Phát hiện:** 9,994 dòng, 5,009 đơn, 1,862 sản phẩm, 2014-01-03 đến 2017-12-30; thiếu 0 giá trị, trùng 0 dòng. Có Profit/Discount/Quantity; KHÔNG có Returns nên phần trả hàng bị loại khỏi phạm vi.
- **Vấn đề mới:** Thế nào là một giao dịch 'lỗ', và quy mô của vấn đề lớn đến đâu?
- **Bằng chứng:** figures/fig00_data_profile, figures/fig00b_data_preparation, tables/s01_data_quality.csv, tables/s01_rq_requirements.csv

### S02. Định nghĩa nhãn lỗ và quy mô vấn đề

- **Vấn đề:** Thế nào là 'lỗ' và nó nghiêm trọng đến mức nào?
- **Cách tiếp cận:** Nhãn Loss = 1 nếu Profit < 0 trên từng dòng hàng; đo tỷ lệ dòng lỗ, tổng USD lỗ, và mức tập trung theo Sub-Category.
- **Phát hiện:** 18.7% dòng lỗ (1,871 dòng); tổng lỗ gộp 156,131 USD so với tổng lãi gộp 442,528 USD (35%). 3 sub-category lỗ nhiều nhất (Binders, Tables, Machines) chiếm 65% tổng lỗ.
- **Vấn đề mới:** Những yếu tố nào đi kèm với các dòng lỗ này? (khám phá từng yếu tố)
- **Bằng chứng:** figures/fig01_define_loss, tables/s02_loss_by_subcategory.csv

### S03. Khám phá các yếu tố đi cùng với lỗ

- **Vấn đề:** Yếu tố nào (chiết khấu, sub-category, vùng, phân khúc, hình thức giao hàng) đi cùng với lỗ?
- **Cách tiếp cận:** So sánh tỷ lệ lỗ theo từng yếu tố, gắn n; heatmap Sub-Category x mức chiết khấu.
- **Phát hiện:** Chiết khấu = 0%: 0% lỗ; chiết khấu > 20%: 97% lỗ. Độ chênh tỷ lệ lỗ giữa mức cao nhất và thấp nhất: Region 22 điểm %, Category 19, Ship Mode 4, Segment 2. Vùng chênh lớn (Central 32% so với West 10%) đi cùng chính sách chiết khấu: tỷ lệ dòng chiết khấu > 20% là 28% ở Central so với 4% ở West.
- **Vấn đề mới:** Khác biệt giữa vùng/category là nguyên nhân độc lập hay chỉ phản ánh chiết khấu và biên sản phẩm? Vì sao chiết khấu > 20% gần như luôn gây lỗ? Có cơ chế nào đứng sau (biên lợi nhuận của sản phẩm)?
- **Bằng chứng:** figures/fig02_loss_by_discount, figures/fig03_heatmap_subcat_discount, figures/fig04_other_factors

### S04. Cơ chế: biên lợi nhuận niêm yết và chiết khấu

- **Vấn đề:** Vì sao chiết khấu cao gây lỗ? Đó là quy luật hay chỉ là tương quan?
- **Cách tiếp cận:** Suy ra biên niêm yết của mỗi dòng: ListMargin = (ListSales - Cost) / ListSales, với Cost = Sales - Profit, ListSales = Sales / (1 - Discount). Kiểm tra: lỗ <=> Discount > ListMargin; và biên có ổn định theo sản phẩm không.
- **Phát hiện:** Quy tắc 'Discount > ListMargin' khớp nhãn lỗ ở 100.0% số dòng. Biên gần như cố định theo sản phẩm (99% sản phẩm xuất hiện nhiều lần có độ lệch chuẩn < 1 điểm %). 15% dòng thuộc sản phẩm có biên <= 20%, nên chiết khấu 20% đã đủ xóa lãi. Biên thấp nhất ở Storage, Supplies, Bookcases.
- **Vấn đề mới:** Nếu lỗ gần như là quy luật số học, ML còn cần để làm gì? Cần so sánh RF với một luật tra biên theo sản phẩm, và kiểm chứng trên sản phẩm chưa từng thấy (cold-start). Trước hết phải thiết kế cách đánh giá không bị rò rỉ.
- **Bằng chứng:** figures/fig05_list_margin, tables/s04_list_margin_by_subcategory.csv

### S05. Thiết kế đánh giá và kiểm soát rò rỉ dữ liệu

- **Vấn đề:** Làm sao đánh giá mô hình công bằng, không để thông tin tương lai hay thông tin của nhãn lọt vào đầu vào?
- **Cách tiếp cận:** Chỉ dùng biến biết khi lập kế hoạch (Discount hiểu là dự kiến); chia fold theo Order ID (StratifiedGroupKFold); chạy thử một rò rỉ cố ý (ProfitMargin) để thấy rò rỉ làm số liệu đẹp giả tạo (khung leakage theo Provost & Fawcett, ch.2).
- **Phát hiện:** AUC chia ngẫu nhiên 0.986, chia theo đơn 0.986 (chênh lệch không đáng kể, nhưng vẫn giữ chia theo nhóm để tránh nghi ngờ rò rỉ giữa các dòng cùng đơn); thêm ProfitMargin cố ý làm AUC nhảy lên 1.000, nên các biến sinh từ Profit bị loại khỏi X.
- **Vấn đề mới:** Với cách đánh giá sạch này, mô hình nào dự đoán lỗ tốt nhất: RF, mô hình đơn giản, hay luật tra biên?
- **Bằng chứng:** figures/fig06_validation_leakage, tables/s05_validation_scenarios.csv, tables/s05_feature_availability.csv

### S06. So sánh các mô hình dự đoán lỗ

- **Vấn đề:** RF dự đoán lỗ chính xác đến đâu so với mô hình đơn giản và luật tra biên theo sản phẩm?
- **Cách tiếp cận:** Dummy, Logistic Regression, Decision Tree (độ sâu 5), Random Forest và 'Margin rule' (luật miền kiến thức, không phải ML); CV 5 fold theo Order ID; AUC, PR-AUC, F1, recall, Brier.
- **Phát hiện:** AUC: RF 0.986, LogReg 0.985, Tree 0.980, Margin rule 0.999. F1: RF 0.859, Margin rule 0.993. Brier RF 0.035 so với LogReg 0.037.
- **Vấn đề mới:** Các chênh lệch nhỏ này có thật hay chỉ do nhiễu của cách chia dữ liệu? Cần khoảng tin cậy.
- **Bằng chứng:** figures/fig07_model_comparison, figures/fig08_roc_pr_confusion, figures/fig09_calibration, tables/s06_cv_summary.csv

### S07. Kiểm định ý nghĩa của khác biệt giữa các mô hình

- **Vấn đề:** RF hơn (hoặc kém) các mô hình khác có thật hay chỉ là nhiễu?
- **Cách tiếp cận:** Bootstrap 500 lần, lấy mẫu lại theo đơn hàng (giữ nguyên các dòng cùng đơn) trên xác suất out-of-fold; khoảng tin cậy 95% của hiệu AUC.
- **Phát hiện:** RF - LogReg: +0.0016 [+0.0002, +0.0030], khoảng tin cậy không chứa 0 (có ý nghĩa); RF - Tree: +0.0066 [+0.0042, +0.0096], khoảng tin cậy không chứa 0 (có ý nghĩa); RF - Margin rule: -0.0127 [-0.0147, -0.0109], khoảng tin cậy không chứa 0 (có ý nghĩa)
- **Vấn đề mới:** Discount quyết định phần lớn kết quả. Khi không có Discount (hoặc chỉ ở vùng chiết khấu mơ hồ) thì mô hình còn dự đoán được gì?
- **Bằng chứng:** figures/fig10_auc_difference_ci, tables/s07_auc_difference_ci.csv

### S08. Mức phụ thuộc vào Discount và vùng chiết khấu mơ hồ

- **Vấn đề:** Hiệu năng cao có phải chỉ nhờ Discount không? Ở vùng chiết khấu 0-20% (nơi lỗ không hiển nhiên), mô hình còn dự đoán tốt không?
- **Cách tiếp cận:** (a) Bỏ Discount VÀ Sales (vì Sales cùng UnitListPrice, Quantity làm lộ lại Discount; kiểm tra: sai số khôi phục tối đa 2.8e-16); (b) chỉ giữ các dòng có chiết khấu trong (0%, 20%].
- **Phát hiện:** Bỏ Discount: AUC RF 0.877, LogReg 0.847 (so với 0.986/0.985 khi có Discount). Vùng 0-20%: AUC RF 0.915, LogReg 0.881, Margin rule 0.956.
- **Vấn đề mới:** Luật tra biên dùng được vì mọi sản phẩm đã có lịch sử. Với sản phẩm MỚI (chưa có lịch sử) thì sao?
- **Bằng chứng:** figures/fig11_discount_dependence, tables/s08_no_discount.csv, tables/s08_ambiguous_zone.csv

### S09. Sản phẩm mới (cold-start)

- **Vấn đề:** Mô hình có dùng được cho sản phẩm chưa có lịch sử không? Đây mới là lúc ML có lý do tồn tại so với luật tra biên.
- **Cách tiếp cận:** Chia fold theo Product ID để sản phẩm trong tập test hoàn toàn chưa thấy; luật tra biên rơi về trung vị biên của Sub-Category.
- **Phát hiện:** Sản phẩm mới: AUC RF 0.982, LogReg 0.984, Margin rule 0.977 (sản phẩm đã biết: RF 0.986, Margin rule 0.999). Mô hình tốt nhất ở kịch bản này: LogReg.
- **Vấn đề mới:** Yếu tố nào mô hình dựa vào, và có thể biến nó thành công cụ sàng lọc kết hợp sản phẩm-chiết khấu?
- **Bằng chứng:** figures/fig12_cold_start, tables/s09_cold_start.csv

### S10. Giải thích mô hình và công cụ sàng lọc

- **Vấn đề:** Yếu tố nào quan trọng nhất (RQ1)? Có biến kết quả thành công cụ hỗ trợ quyết định nhập hàng và khuyến mãi không?
- **Cách tiếp cận:** Permutation importance trên fold test (không dùng importance mặc định của cây); ma trận rủi ro lỗ theo Sub-Category x mức chiết khấu dự kiến, đối chiếu với tỷ lệ quan sát được.
- **Phát hiện:** Quan trọng nhất: Discount (0.236), rồi Sub-Category (0.036), Category (0.008); Ship Mode/ShipDays/Region/Segment gần như bằng 0 (khác biệt vùng ở S03 nhiều khả năng phản ánh chính sách chiết khấu hơn là tác động độc lập của vùng). Ma trận rủi ro của RF lệch trung bình 0.162 so với tỷ lệ quan sát được, lệch nhiều nhất ở chiết khấu 40% (0.27), nơi dữ liệu thưa; ở các ô thưa này bảng quan sát được đáng tin hơn RF. Ở chiết khấu 30%, nhóm rủi ro cao nhất: Tables, Bookcases, Chairs.
- **Vấn đề mới:** Mô hình sai ở những dòng nào, và sai lầm đó kinh tế có đáng kể không?
- **Bằng chứng:** figures/fig13_permutation_importance, figures/fig14_risk_matrix, tables/s10_permutation_importance.csv, tables/s10_risk_matrix_model.csv

### S11. Phân tích lỗi của Random Forest

- **Vấn đề:** Mô hình sai ở những dòng nào, và sai lầm có đắt không?
- **Cách tiếp cận:** Từ dự đoán out-of-fold: phân loại TP/FP/FN/TN; đo khoảng cách tới điểm hòa vốn (Discount - ListMargin); thống kê dòng lỗ bị bỏ sót theo Sub-Category và theo USD.
- **Phát hiện:** Bỏ sót 401 dòng lỗ (21% số dòng lỗ), gắn nhầm 81 dòng lãi. Khoảng cách trung vị tới hòa vốn: 0.090 ở dòng sai so với 0.270 ở dòng đúng. Các dòng lỗ bị bỏ sót chiếm 9% tổng USD lỗ (13,714 USD).
- **Vấn đề mới:** Chọn ngưỡng cảnh báo thế nào để đáng tiền nhất, và so với một quy tắc đơn giản (trần chiết khấu 20%) thì sao?
- **Bằng chứng:** figures/fig15_error_analysis, tables/s11_error_summary.csv, tables/s11_missed_by_subcategory.csv

### S12. Giá trị quyết định: chọn ngưỡng cảnh báo

- **Vấn đề:** Dùng điểm rủi ro để sàng lọc (không bán / giảm chiết khấu) thì lợi bao nhiêu, và hơn quy tắc trần chiết khấu 20% không?
- **Cách tiếp cận:** Giả định đơn giản, nêu rõ: dòng bị gắn cờ sẽ không được bán ở mức chiết khấu đó, bỏ qua ảnh hưởng lên nhu cầu. Giá trị ròng = -tổng Profit của các dòng bị gắn cờ. So RF theo ngưỡng với quy tắc 'Discount > 20%' (biểu đồ lợi tích lũy theo Provost & Fawcett, ch.8).
- **Phát hiện:** Ngưỡng 0,5: gắn cờ 15.5% dòng, bắt 91% USD lỗ, bỏ lỡ 0.3% USD lãi, giá trị ròng 140,886 USD. Ngưỡng tốt nhất 0.40: ròng 144,826 USD. Quy tắc trần 20%: gắn cờ 13.9%, bắt 89% USD lỗ, bỏ lỡ 0.7% USD lãi, ròng 135,376 USD. Margin rule (ngưỡng 0,5): gắn cờ 18.5%, bắt 100%, bỏ lỡ 0.0%, ròng 155,452 USD.
- **Vấn đề mới:** Kết quả có bền theo thời gian không? Mô hình huấn luyện trên quá khứ có dự đoán đúng năm sau không?
- **Bằng chứng:** figures/fig16_decision_value, tables/s12_threshold_value.csv, tables/s12_rule_discount_cap_20.csv

### S13. Kiểm tra theo thời gian

- **Vấn đề:** Mô hình huấn luyện trên quá khứ có còn đúng với năm sau không?
- **Cách tiếp cận:** Huấn luyện trên 2014-2016 (6,682 dòng), kiểm tra trên 2017 (3,312 dòng); 3% dòng 2017 thuộc sản phẩm chưa xuất hiện trước đó.
- **Phát hiện:** AUC 2017: RF 0.987, LogReg 0.985, Tree 0.981, Margin rule 0.999.
- **Vấn đề mới:** Vậy cần sửa ô nào trước để lấy lại nhiều lợi nhuận nhất, và có thể diễn đạt thành quy tắc mà quản lý áp dụng được không?
- **Bằng chứng:** figures/fig17_temporal_check, tables/s13_temporal_check.csv

### S14. Bản đồ rò rỉ lợi nhuận: sửa ở đâu trước?

- **Vấn đề:** Lỗ tập trung ở những ô nào (Sub-Category x mức chiết khấu) và ở đâu về địa lý, để sửa đúng chỗ trước?
- **Cách tiếp cận:** Gộp tổng lỗ USD theo ô (Sub-Category, mức chiết khấu làm tròn 1%), xếp giảm dần, tính tỷ lệ tích lũy (Pareto); thêm tổng lỗ theo bang.
- **Phát hiện:** Tổng lỗ gộp 156,131 USD, bằng 35% lãi gộp (442,528 USD) và 55% lãi ròng (286,397 USD). Chỉ 5/29 ô gây 50% tổng lỗ, 11 ô gây 80%, 16 ô gây 90%. Ô lỗ nhất: Binders @80% (21,909 USD), Machines @70% (19,579 USD), Binders @70% (16,601 USD). Bang lỗ nhiều nhất: Texas (24% tổng lỗ), Ohio, Pennsylvania.
- **Vấn đề mới:** Làm sao biến mô hình thành quy tắc ngắn gọn, kiểm tra được, mà quản lý có thể áp dụng, và nó có đáng giá trên dữ liệu tương lai không?
- **Bằng chứng:** figures/fig20_profit_leak_map, tables/s14_loss_cells.csv, tables/s14_loss_by_state.csv

### S15. Quy tắc chiết khấu từ mô hình: cây quyết định thay thế và bảng trần

- **Vấn đề:** Làm sao biến kết quả Random Forest thành quy tắc ngắn, kiểm tra được, và quy tắc đó có đáng giá trên năm chưa thấy (2017)?
- **Cách tiếp cận:** (a) Cây quyết định nông học xác suất lỗ do RF dự đoán (surrogate), đo độ trung thực (R²) so với RF qua CV theo đơn. (b) Bảng trần chiết khấu theo Sub-Category = phân vị q của biên niêm yết; q chọn trên 2016 (học từ 2014-2015), bảng cuối học từ 2014-2016 và kiểm tra trên 2017; so với trần phẳng 20% và RF. Giả định: dòng vượt trần không được bán, bỏ qua ảnh hưởng nhu cầu.
- **Phát hiện:** Cây hồi quy độ sâu 3 tái tạo xác suất lỗ của RF với R² = 0.91 (CV theo đơn), AUC so với thực tế 0.956. Năm 2017 (tổng lỗ gộp 53,836 USD): trần phẳng 20% bắt 89% lỗ, bỏ lỡ 0.3% lãi, giá trị ròng 47,570 USD; trần theo Sub-Category bắt 92%, bỏ lỡ 0.7%, ròng 48,613 USD; RF bắt 92%, bỏ lỡ 0.4%, ròng 48,849 USD.
- **Vấn đề mới:** Đóng gói: hình giải thích cho người mới, dữ liệu cho Power BI, và chuỗi vấn đề cho paper/slide.
- **Bằng chứng:** figures/fig21_surrogate_tree, figures/fig22_guardrail, tables/s15_surrogate_tree.csv, tables/s15_tree_rules.txt, tables/s15_guardrail_caps.csv, tables/s15_guardrail_test2017.csv

### S16. Hình khái niệm cho người đọc mới

- **Vấn đề:** Làm sao giải thích quy trình và Random Forest cho người chưa biết kỹ thuật này?
- **Cách tiếp cận:** Sơ đồ quy trình (framework figure) và minh họa RF: nhiều cây nông, mỗi cây bỏ phiếu cho một dòng hàng thật; xác suất = tỷ lệ phiếu 'Loss'.
- **Phát hiện:** Ví dụ minh họa: 26/50 cây bỏ phiếu 'Loss' cho một dòng hàng thật (mô hình rút gọn 3 biến, chỉ để minh họa).
- **Vấn đề mới:** Đóng gói bằng chứng thành bảng dữ liệu cho Power BI, paper và slide.
- **Bằng chứng:** figures/fig18_framework, figures/fig23_architecture, figures/fig19_rf_explainer
