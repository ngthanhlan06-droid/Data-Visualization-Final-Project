"""S13 - Kiểm tra theo thời gian: huấn luyện 2014-2016, kiểm tra 2017."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.metrics import roc_auc_score, f1_score, average_precision_score
import data_prep, story
from ml import make_models
from config import TAB, TARGET, PLAN_NUM, PLAN_CAT, C_LOSS, C_NEUTRAL, C_ACCENT
from viz_style import set_style, save


def run():
    set_style()
    df = data_prep.load_clean()
    cols = PLAN_NUM + PLAN_CAT + ["Product ID", "ListMargin"]
    tr, te = df[df.OrderYear <= 2016], df[df.OrderYear == 2017]
    rows = []
    for name, m in make_models(PLAN_NUM, PLAN_CAT, with_lookup=True).items():
        if name == "Dummy":
            continue
        mm = clone(m).fit(tr[cols], tr[TARGET])
        p = mm.predict_proba(te[cols])[:, 1]
        rows.append(dict(model=name, AUC=roc_auc_score(te[TARGET], p), PR_AUC=average_precision_score(te[TARGET], p),
                         F1=f1_score(te[TARGET], (p >= .5).astype(int))))
    t = pd.DataFrame(rows).set_index("model").loc[["LogReg", "Tree", "RF", "Lookup"]]
    t.to_csv(TAB / "s13_temporal_check.csv")
    new_prod = (~te["Product ID"].isin(tr["Product ID"])).mean()
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    ax.bar(["LogReg", "Tree", "RF", "Margin rule"], t.AUC, color=[C_NEUTRAL, C_NEUTRAL, C_LOSS, C_ACCENT])
    for i, v in enumerate(t.AUC):
        ax.text(i, v + .01, f"{v:.3f}", ha="center", fontsize=9)
    ax.set(ylim=(0.5, 1.05), ylabel="ROC-AUC on 2017", title="Train 2014-2016, test 2017")
    save(fig, "fig17_temporal_check")
    story.add(13, "Kiểm tra theo thời gian",
        problem="Mô hình huấn luyện trên quá khứ có còn đúng với năm sau không?",
        approach=f"Huấn luyện trên 2014-2016 ({len(tr):,} dòng), kiểm tra trên 2017 ({len(te):,} dòng); {new_prod:.0%} dòng 2017 thuộc sản phẩm chưa xuất hiện trước đó.",
        finding=f"AUC 2017: RF {t.loc['RF','AUC']:.3f}, LogReg {t.loc['LogReg','AUC']:.3f}, Tree {t.loc['Tree','AUC']:.3f}, Margin rule {t.loc['Lookup','AUC']:.3f}.",
        new_problem="Vậy cần sửa ô nào trước để lấy lại nhiều lợi nhuận nhất, và có thể diễn đạt thành quy tắc mà quản lý áp dụng được không?",
        evidence=["figures/fig17_temporal_check", "tables/s13_temporal_check.csv"])


if __name__ == "__main__":
    run()
