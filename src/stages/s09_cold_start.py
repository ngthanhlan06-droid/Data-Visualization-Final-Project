"""S09 - Sản phẩm mới (cold-start): chia fold theo Product ID."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import data_prep, story
from ml import make_models, run_cv, summarise
from config import TAB, PLAN_NUM, PLAN_CAT, C_LOSS, C_NEUTRAL, C_ACCENT
from viz_style import set_style, save


def run():
    set_style()
    df = data_prep.load_clean()
    cols = PLAN_NUM + PLAN_CAT + ["Product ID", "ListMargin"]
    models = {k: v for k, v in make_models(PLAN_NUM, PLAN_CAT, with_lookup=True).items() if k != "Dummy"}
    res, _ = run_cv(df, models, cols, df["Product ID"].values)     # mọi dòng của một sản phẩm cùng nằm trong một fold
    s = summarise(res, ["LogReg", "Tree", "RF", "Lookup"]); s.to_csv(TAB / "s09_cold_start.csv")
    warm = summarise(pd.read_csv(TAB / "s06_cv_folds.csv"), ["LogReg", "Tree", "RF", "Lookup"])

    fig, ax = plt.subplots(1, 2, figsize=(8.5, 3.3), sharey=True)
    nm = ["LogReg", "Tree", "RF", "Lookup"]; lab = ["LogReg", "Tree", "RF", "Margin rule"]
    for a, tab, title in [(ax[0], warm, "(a) Known products (split by order)"), (ax[1], s, "(b) New products (split by product)")]:
        a.bar(range(4), [tab.loc[n, "AUC_mean"] for n in nm], yerr=[tab.loc[n, "AUC_std"] for n in nm],
              color=[C_NEUTRAL, C_NEUTRAL, C_LOSS, C_ACCENT], capsize=3)
        for i, n in enumerate(nm):
            a.text(i, tab.loc[n, "AUC_mean"] + 0.02, f"{tab.loc[n, 'AUC_mean']:.3f}", ha="center", fontsize=8)
        a.set_xticks(range(4), lab); a.set(title=title, ylim=(0.5, 1.06))
    ax[0].set_ylabel("ROC-AUC (mean ± SD)")
    fig.tight_layout(); save(fig, "fig12_cold_start")
    best = s["AUC_mean"].idxmax()
    story.add(9, "Sản phẩm mới (cold-start)",
        problem="Mô hình có dùng được cho sản phẩm chưa có lịch sử không? Đây mới là lúc ML có lý do tồn tại so với luật tra biên.",
        approach="Chia fold theo Product ID để sản phẩm trong tập test hoàn toàn chưa thấy; luật tra biên rơi về trung vị biên của Sub-Category.",
        finding=(f"Sản phẩm mới: AUC RF {s.loc['RF','AUC_mean']:.3f}, LogReg {s.loc['LogReg','AUC_mean']:.3f}, "
                 f"Margin rule {s.loc['Lookup','AUC_mean']:.3f} (sản phẩm đã biết: RF {warm.loc['RF','AUC_mean']:.3f}, "
                 f"Margin rule {warm.loc['Lookup','AUC_mean']:.3f}). Mô hình tốt nhất ở kịch bản này: {best}."),
        new_problem="Yếu tố nào mô hình dựa vào, và có thể biến nó thành công cụ sàng lọc kết hợp sản phẩm-chiết khấu?",
        evidence=["figures/fig12_cold_start", "tables/s09_cold_start.csv"])


if __name__ == "__main__":
    run()
