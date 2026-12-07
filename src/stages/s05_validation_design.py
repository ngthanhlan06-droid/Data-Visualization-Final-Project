"""S05 - Thiết kế đánh giá: tránh rò rỉ dữ liệu."""
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
import data_prep, story
from ml import make_models, run_cv, summarise
from config import TAB, TARGET, PLAN_NUM, PLAN_CAT, SEED, N_FOLDS, C_LOSS, C_PROFIT, C_NEUTRAL
from viz_style import set_style, save


def run():
    warnings.filterwarnings("ignore", message="The groups parameter is ignored")
    set_style()
    df = data_prep.load_clean()
    g = df["Order ID"].values
    cols = PLAN_NUM + PLAN_CAT
    rf = {"RF": make_models(PLAN_NUM, PLAN_CAT, n_trees=150)["RF"]}
    r_rand, _ = run_cv(df, rf, cols, g, cv=StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED))
    r_grp, _ = run_cv(df, rf, cols, g)
    leak_cols = cols + ["ProfitMargin"]
    rf_leak = {"RF": make_models(PLAN_NUM + ["ProfitMargin"], PLAN_CAT, n_trees=150)["RF"]}
    r_leak, _ = run_cv(df, rf_leak, leak_cols, g)
    res = pd.DataFrame({
        "scenario": ["Random row split", "Grouped by Order ID", "Grouped + leaky ProfitMargin"],
        "AUC": [r_rand.AUC.mean(), r_grp.AUC.mean(), r_leak.AUC.mean()],
        "AUC_sd": [r_rand.AUC.std(), r_grp.AUC.std(), r_leak.AUC.std()]})
    res.to_csv(TAB / "s05_validation_scenarios.csv", index=False)

    avail = pd.DataFrame([
        ("Category, Sub-Category", "Có", "Thuộc tính sản phẩm"),
        ("Quantity, UnitListPrice", "Có", "Kế hoạch đơn hàng"),
        ("Discount (dự kiến)", "Có", "Biến quyết định của kế hoạch khuyến mãi"),
        ("Sales", "Có (dẫn xuất)", "= UnitListPrice x Quantity x (1 - Discount)"),
        ("Segment, Region, OrderMonth", "Có", "Biết khi lập kế hoạch bán"),
        ("Ship Mode, ShipDays", "Không", "Chỉ biết sau khi đặt hàng; chỉ dùng cho RQ1"),
        ("Profit, ProfitMargin, ListMargin", "Không (nhãn)", "Sinh từ Profit; bị cấm trong X")],
        columns=["variable", "known_at_planning", "note"])
    avail.to_csv(TAB / "s05_feature_availability.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 3.3))
    cols_ = [C_NEUTRAL, C_PROFIT, C_LOSS]
    labels = [
        "Random row split",
        "Grouped by Order ID",
        "Grouped + leaky\nProfitMargin",
    ]
    ax.bar(labels, res.AUC, yerr=res.AUC_sd, color=cols_, capsize=3)
    for i, v in enumerate(res.AUC):
        ax.text(i, v + 0.012, f"{v:.3f}", ha="center", fontsize=9)
    ax.set(ylim=(0.5, 1.06), ylabel="ROC-AUC (mean ± SD, 5 folds)", title="Validation design and a deliberate leak")
    plt.setp(ax.get_xticklabels(), ha="center", fontsize=7)
    save(fig, "fig06_validation_leakage")
    d = res.AUC[0] - res.AUC[1]
    note = ("chênh lệch không đáng kể, nhưng vẫn giữ chia theo nhóm để tránh nghi ngờ rò rỉ giữa các dòng cùng đơn"
            if abs(d) < 0.005 else "chia ngẫu nhiên theo dòng cho kết quả lạc quan hơn")
    story.add(5, "Thiết kế đánh giá và kiểm soát rò rỉ dữ liệu",
        problem="Làm sao đánh giá mô hình công bằng, không để thông tin tương lai hay thông tin của nhãn lọt vào đầu vào?",
        approach=("Chỉ dùng biến biết khi lập kế hoạch (Discount hiểu là dự kiến); chia fold theo Order ID (StratifiedGroupKFold); "
                  "chạy thử một rò rỉ cố ý (ProfitMargin) để thấy rò rỉ làm số liệu đẹp giả tạo (khung leakage theo Provost & Fawcett, ch.2)."),
        finding=(f"AUC chia ngẫu nhiên {res.AUC[0]:.3f}, chia theo đơn {res.AUC[1]:.3f} ({note}); "
                 f"thêm ProfitMargin cố ý làm AUC nhảy lên {res.AUC[2]:.3f}, nên các biến sinh từ Profit bị loại khỏi X."),
        new_problem="Với cách đánh giá sạch này, mô hình nào dự đoán lỗ tốt nhất: RF, mô hình đơn giản, hay luật tra biên?",
        evidence=["figures/fig06_validation_leakage", "tables/s05_validation_scenarios.csv",
                  "tables/s05_feature_availability.csv"])


if __name__ == "__main__":
    run()
