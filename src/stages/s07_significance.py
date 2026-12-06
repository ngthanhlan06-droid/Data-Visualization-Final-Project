"""S07 - Chênh lệch giữa các mô hình có ý nghĩa không? Bootstrap theo đơn hàng."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
import data_prep, story
from config import TAB, OOF, TARGET, SEED, C_LOSS, C_NEUTRAL
from viz_style import set_style, save, is_paper_output, paper_size

B = 500


def run():
    set_style()
    df = data_prep.load_clean()
    oof = pd.read_csv(OOF)
    y = df[TARGET].values
    idx_by_order = df.groupby("Order ID").indices
    orders = list(idx_by_order.values())
    rng = np.random.default_rng(SEED)
    pairs = {"RF - LogReg": ("p_RF", "p_LogReg"), "RF - Tree": ("p_RF", "p_Tree"),
             "RF - Margin rule": ("p_RF", "p_Lookup")}
    diffs = {k: [] for k in pairs}
    for _ in range(B):
        pick = rng.integers(0, len(orders), len(orders))
        ix = np.concatenate([orders[i] for i in pick])
        yb = y[ix]
        if yb.min() == yb.max():
            continue
        aucs = {c: roc_auc_score(yb, oof[c].values[ix]) for c in {"p_RF", "p_LogReg", "p_Tree", "p_Lookup"}}
        for k, (a, b) in pairs.items():
            diffs[k].append(aucs[a] - aucs[b])
    rows = []
    for k, v in diffs.items():
        v = np.array(v)
        rows.append(dict(comparison=k, mean_diff=v.mean(), ci_low=np.percentile(v, 2.5), ci_high=np.percentile(v, 97.5),
                         share_positive=(v > 0).mean()))
    t = pd.DataFrame(rows); t.to_csv(TAB / "s07_auc_difference_ci.csv", index=False)

    paper = is_paper_output()
    figsize = paper_size("fig10_auc_difference_ci") if paper else (5.6, 2.8)
    layout = {"constrained_layout": True} if paper else {"layout": "tight"}
    fig, ax = plt.subplots(figsize=figsize, **layout)
    short_labels = {"RF - LogReg": "RF - LogReg", "RF - Tree": "RF - Tree", "RF - Margin rule": "RF - Margin"}
    for i, r in t.iterrows():
        ax.hlines(i, r.ci_low, r.ci_high, color=C_NEUTRAL, lw=1)
        ax.scatter(r.mean_diff, i, color=C_LOSS, zorder=3)
    ax.axvline(0, color="k", lw=1)
    labels = [short_labels[label] if paper else label for label in t.comparison]
    ax.set_yticks(range(len(t)), labels)
    ax.set(xlabel="ROC-AUC difference (95% bootstrap CI)", ylabel="")
    save(fig, "fig10_auc_difference_ci")
    f = lambda k: t[t.comparison == k].iloc[0]
    def verdict(r):
        return "khoảng tin cậy không chứa 0 (có ý nghĩa)" if (r.ci_low > 0 or r.ci_high < 0) else "khoảng tin cậy chứa 0 (chưa kết luận được)"
    story.add(7, "Kiểm định ý nghĩa của khác biệt giữa các mô hình",
        problem="RF hơn (hoặc kém) các mô hình khác có thật hay chỉ là nhiễu?",
        approach=f"Bootstrap {B} lần, lấy mẫu lại theo đơn hàng (giữ nguyên các dòng cùng đơn) trên xác suất out-of-fold; khoảng tin cậy 95% của hiệu AUC.",
        finding=("; ".join(f"{k}: {f(k).mean_diff:+.4f} [{f(k).ci_low:+.4f}, {f(k).ci_high:+.4f}], {verdict(f(k))}" for k in pairs)),
        new_problem="Discount quyết định phần lớn kết quả. Khi không có Discount (hoặc chỉ ở vùng chiết khấu mơ hồ) thì mô hình còn dự đoán được gì?",
        evidence=["figures/fig10_auc_difference_ci", "tables/s07_auc_difference_ci.csv"])


if __name__ == "__main__":
    run()
