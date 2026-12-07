"""Cấu hình chung: đường dẫn, seed, nhóm biến, bảng màu."""
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "superstore.csv"
OUTPUT_ROOT = Path(os.environ.get("PIPELINE_OUTPUT_ROOT", ROOT))
PROC = OUTPUT_ROOT / "data" / "processed"
CLEAN = PROC / "superstore_clean.csv"
OOF = PROC / "oof_predictions.csv"
FIG = Path(os.environ.get("FIGURE_OUTPUT_DIR", "outputs/figures"))
if not FIG.is_absolute():
    FIG = ROOT / FIG
TAB = OUTPUT_ROOT / "outputs" / "tables"
STORY = ROOT / "outputs" / "story"
PBI = ROOT / "powerbi"
DOCS = ROOT / "docs"

SEED = 42
N_FOLDS = 5
TARGET = "Loss"          # 1 nếu Profit < 0 (đơn vị phân tích: một dòng hàng trong đơn)

# Biến BIẾT TẠI THỜI ĐIỂM LẬP KẾ HOẠCH khuyến mãi/nhập hàng ("PLAN").
# Discount ở đây hiểu là mức chiết khấu DỰ KIẾN. Sales = đơn giá niêm yết x số lượng x (1 - Discount).
PLAN_NUM = ["Sales", "Quantity", "Discount", "UnitListPrice", "OrderMonth"]
PLAN_CAT = ["Category", "Sub-Category", "Segment", "Region"]
# Biến ghi nhận được nhưng chỉ biết SAU khi đặt hàng (dùng để trả lời RQ1 về liên hệ, không dùng để triển khai)
FULL_NUM = PLAN_NUM + ["ShipDays"]
FULL_CAT = PLAN_CAT + ["Ship Mode"]
# TUYỆT ĐỐI không đưa vào X: Profit, ProfitMargin, ListMargin (sinh từ Profit)

DISC_LEVELS = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7]

# Okabe-Ito (an toàn cho người mù màu)
C_LOSS, C_PROFIT, C_NEUTRAL, C_ACCENT = "#D55E00", "#0072B2", "#7F7F7F", "#009E73"
