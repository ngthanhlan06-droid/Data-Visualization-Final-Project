"""S10 - Giải thích mô hình (RQ1) và công cụ sàng lọc sản phẩm x chiết khấu."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance
import data_prep, story
from ml import make_models, splitter
from config import (TAB, TARGET, PLAN_NUM, PLAN_CAT, FULL_NUM, FULL_CAT, DISC_LEVELS, SEED, C_LOSS, C_PROFIT)
from viz_style import set_style, save, is_paper_output, paper_size


def perm(df):
    cols = FULL_NUM + FULL_CAT
    X, y = df[cols], df[TARGET].values
    imps = []
    for tr, te in splitter().split(X, y, df["Order ID"].values):
        m = make_models(FULL_NUM, FULL_CAT, n_trees=200)["RF"].fit(X.iloc[tr], y[tr])
        r = permutation_importance(m, X.iloc[te], y[te], scoring="roc_auc", n_repeats=5, random_state=SEED, n_jobs=1)
        imps.append(r.importances_mean)
    imp = pd.DataFrame(imps, columns=cols)
    return pd.DataFrame({"mean": imp.mean(), "std": imp.std()}).sort_values("mean")


def run():
    set_style()
    df = data_prep.load_clean()
    imp = perm(df); imp.to_csv(TAB / "s10_permutation_importance.csv")
    paper = is_paper_output()
    figsize = paper_size("fig13_permutation_importance") if paper else (5.6, 3.8)
    layout = {"constrained_layout": True} if paper else {"layout": "tight"}
    fig, ax = plt.subplots(figsize=figsize, **layout)
    ax.barh(imp.index, imp["mean"], xerr=imp["std"], color=C_LOSS, ecolor="k", capsize=2)
    ax.set(xlabel="ROC-AUC drop (mean ± SD)")
    save(fig, "fig13_permutation_importance")

    # Công cụ sàng lọc: rủi ro lỗ theo Sub-Category x mức chiết khấu dự kiến
    cols = PLAN_NUM + PLAN_CAT
    rf = make_models(PLAN_NUM, PLAN_CAT)["RF"].fit(df[cols], df[TARGET].values)
    subs = sorted(df["Sub-Category"].unique())
    pred = pd.DataFrame(index=subs, columns=DISC_LEVELS, dtype=float)
    emp = pred.copy()
    for s in subs:
        sub = df[df["Sub-Category"] == s]
        samp = sub.sample(min(300, len(sub)), random_state=SEED)
        for d in DISC_LEVELS:
            x = samp.copy(); x["Discount"] = d; x["Sales"] = x["UnitListPrice"] * x["Quantity"] * (1 - d)
            pred.loc[s, d] = rf.predict_proba(x[cols])[:, 1].mean()
            emp.loc[s, d] = (sub["ListMargin"] < d).mean()
    order = pred[0.3].sort_values(ascending=False).index
    pred, emp = pred.loc[order], emp.loc[order]
    pred.to_csv(TAB / "s10_risk_matrix_model.csv"); emp.to_csv(TAB / "s10_risk_matrix_empirical.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True)
    for a, M, t in [(axes[0], pred, "(a) RF predicted P(loss)"), (axes[1], emp, "(b) Observed share with list margin < discount")]:
        im = a.imshow(M.values.astype(float), cmap="Oranges", vmin=0, vmax=1, aspect="auto"); a.grid(False)
        a.set_xticks(range(len(DISC_LEVELS)), [f"{int(d*100)}%" for d in DISC_LEVELS])
        a.set_yticks(range(len(M)), M.index); a.set(title=t, xlabel="Planned discount")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = float(M.values[i, j]); a.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                                                   color="w" if v > .6 else "k")
    fig.tight_layout(); save(fig, "fig14_risk_matrix")
    diff = np.abs(pred.values.astype(float) - emp.values.astype(float))
    gap = float(diff.mean())
    by_d = pd.Series(diff.mean(axis=0), index=DISC_LEVELS)
    worst_d = by_d.idxmax()
    top = imp.sort_values("mean", ascending=False)
    story.add(10, "Giải thích mô hình và công cụ sàng lọc",
        problem="Yếu tố nào quan trọng nhất (RQ1)? Có biến kết quả thành công cụ hỗ trợ quyết định nhập hàng và khuyến mãi không?",
        approach="Permutation importance trên fold test (không dùng importance mặc định của cây); ma trận rủi ro lỗ theo Sub-Category x mức chiết khấu dự kiến, đối chiếu với tỷ lệ quan sát được.",
        finding=(f"Quan trọng nhất: {top.index[0]} ({top['mean'].iloc[0]:.3f}), rồi {top.index[1]} ({top['mean'].iloc[1]:.3f}), "
                 f"{top.index[2]} ({top['mean'].iloc[2]:.3f}); Ship Mode/ShipDays/Region/Segment gần như bằng 0 "
                 f"(khác biệt vùng ở S03 nhiều khả năng phản ánh chính sách chiết khấu hơn là tác động độc lập của vùng). "
                 f"Ma trận rủi ro của RF lệch trung bình {gap:.3f} so với tỷ lệ quan sát được, lệch nhiều nhất ở chiết khấu {int(worst_d*100)}% "
                 f"({by_d[worst_d]:.2f}), nơi dữ liệu thưa; ở các ô thưa này bảng quan sát được đáng tin hơn RF. "
                 f"Ở chiết khấu 30%, nhóm rủi ro cao nhất: {', '.join(pred[0.3].sort_values(ascending=False).index[:3])}."),
        new_problem="Mô hình sai ở những dòng nào, và sai lầm đó kinh tế có đáng kể không?",
        evidence=["figures/fig13_permutation_importance", "figures/fig14_risk_matrix",
                  "tables/s10_permutation_importance.csv", "tables/s10_risk_matrix_model.csv"])


if __name__ == "__main__":
    run()
