# Topic và RQ tinh chỉnh (cùng dataset, cùng method đã nộp)

1. **Working research title:** Root Cause Analysis of Profitability Erosion in Retail Sales: A Random Forest Discount Guardrail for Loss-Making Order Lines
2. **Research questions:**
   - **RQ1 (root cause).** Where does profit erosion come from: which combinations of discount level, product sub-category and region concentrate the losses, and which factors are most strongly associated with loss-making order lines?
   - **RQ2 (prediction and decision).** How accurately can a Random Forest flag loss-making order lines before they are sold, compared with simpler baselines, and can its output be turned into a short, testable discount rule (a guardrail) that recovers profit on unseen data (2017)?
3. **Dataset:** Superstore sales dataset (Kaggle), 9,994 order lines (2014-2017), https://www.kaggle.com/datasets/jacopoferretti/superstore-dataset
4. **Technique (không đổi):** Family C, Random Forest Classifier and Feature Importance Analysis. Giải thích mô hình bằng permutation importance và một cây quyết định nông "dịch" rừng thành quy tắc (công cụ giải thích của RF, không phải kỹ thuật mới).

## Ghi chú gửi giảng viên (tùy chọn, nếu muốn minh bạch)
> Em giữ nguyên dataset và kỹ thuật đã đăng ký (Random Forest, Family C). Do bộ Superstore không có dữ liệu trả hàng nên em bỏ phần returns, và tinh chỉnh RQ theo hướng nguyên nhân gốc và quy tắc chiết khấu áp dụng được. Em xin thầy/cô lưu ý ạ.
