"""S06 - So sánh mô hình (RQ2)."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score, confusion_matrix
import data_prep, story
from ml import make_models, run_cv, summarise
from config import TAB, OOF, TARGET, PLAN_NUM, PLAN_CAT, C_LOSS, C_PROFIT, C_NEUTRAL, C_ACCENT
from viz_style import set_style, save, is_paper_output, paper_size

ORDER = ["Dummy", "LogReg", "Tree", "RF", "Lookup"]
LABEL = {"Dummy": "Dummy", "LogReg": "LogReg", "Tree": "Tree", "RF": "RF", "Lookup": "Margin rule"}


def run():
    set_style()
    df = data_prep.load_clean()
    cols = PLAN_NUM + PLAN_CAT + ["Product ID", "ListMargin"]   # ListMargin chỉ dùng trong fit của Lookup
    models = make_models(PLAN_NUM, PLAN_CAT, with_lookup=True)
    res, oof = run_cv(df, models, cols, df["Order ID"].values)
    res.to_csv(TAB / "s06_cv_folds.csv", index=False)
    summ = summarise(res, ORDER); summ.to_csv(TAB / "s06_cv_summary.csv")
    pd.concat([df[["Row ID"]], pd.DataFrame({f"p_{k}": v for k, v in oof.items()})], axis=1).to_csv(OOF, index=False)

    paper = is_paper_output()
    figsize = paper_size("fig07_model_comparison") if paper else (10, 3.2)
    layout = {"constrained_layout": True} if paper else {"layout": "tight"}
    fig, axes = plt.subplots(2, 2, figsize=figsize, **layout)
    axes = axes.ravel()
    if paper:
        plotted_models = ["LogReg", "Tree", "RF", "Lookup"]
        short_labels = {"LogReg": "LogReg", "Tree": "Tree", "RF": "RF", "Lookup": "Margin"}
        markers = ["o", "s", "^", "D"]
        for ax, m in zip(axes, ["AUC", "PR_AUC", "F1", "Recall"]):
            for i, name in enumerate(plotted_models):
                v = res.loc[res.model == name, m]
                color = C_LOSS if name == "RF" else C_NEUTRAL
                ax.scatter([i] * len(v), v, s=12, marker=markers[i], color=color, alpha=.85, zorder=3)
                ax.hlines(v.mean(), i - .3, i + .3, color=color, lw=0.9)
            ax.set_xticks(range(len(plotted_models)), [short_labels[n] for n in plotted_models])
            ax.set(ylim=(0.75, 1.0), ylabel="PR-AUC" if m == "PR_AUC" else m)
    else:
        for ax, m in zip(axes, ["AUC", "PR_AUC", "F1", "Recall"]):
            for i, name in enumerate(ORDER):
                v = res.loc[res.model == name, m]
                ax.scatter([i] * len(v), v, s=10, color=C_NEUTRAL, alpha=.7, zorder=3)
                ax.hlines(v.mean(), i - .3, i + .3, color=C_LOSS if name == "RF" else "k", lw=1)
            ax.set_xticks(range(len(ORDER)), [LABEL[n] for n in ORDER], rotation=35, ha="right")
            ax.set(title="", ylim=(0, 1.02), ylabel=m)
    if paper:
        for ax, letter in zip(axes, "abcd"):
            ax.text(-0.14, 1.04, letter, transform=ax.transAxes, fontsize=8,
                    fontweight="bold", va="bottom", ha="left", clip_on=False)
    else:
        for ax, letter in zip(axes, "abcd"):
            ax.text(-0.12, 1.02, letter, transform=ax.transAxes,
                    fontsize=8, fontweight="bold", va="bottom")
    save(fig, "fig07_model_comparison")

    y = df[TARGET].values
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.4))
    for name, c in [("LogReg", C_NEUTRAL), ("RF", C_LOSS), ("Lookup", C_ACCENT)]:
        f, t, _ = roc_curve(y, oof[name]); ax[0].plot(f, t, color=c, label=f"{LABEL[name]} (AUC={roc_auc_score(y, oof[name]):.3f})")
        p, r, _ = precision_recall_curve(y, oof[name]); ax[1].plot(r, p, color=c, label=f"{LABEL[name]} (AP={average_precision_score(y, oof[name]):.3f})")
    ax[0].plot([0, 1], [0, 1], "k:", lw=1); ax[1].axhline(y.mean(), color="k", ls=":", lw=1)
    ax[0].set(xlabel="False positive rate", ylabel="True positive rate", title="(a) ROC")
    ax[1].set(xlabel="Recall", ylabel="Precision", title="(b) Precision-Recall")
    ax[0].legend(fontsize=7, loc="lower right"); ax[1].legend(fontsize=7, loc="lower left")
    cm = confusion_matrix(y, (oof["RF"] >= .5).astype(int))
    ax[2].imshow(cm, cmap="Blues"); ax[2].grid(False)
    for (i, j), v in np.ndenumerate(cm):
        ax[2].text(j, i, f"{v:,}\n({v / cm[i].sum():.0%})", ha="center", va="center",
                   color="w" if v > cm.max() / 2 else "k", fontsize=9)
    ax[2].set_xticks([0, 1], ["Profit", "Loss"]); ax[2].set_yticks([0, 1], ["Profit", "Loss"])
    ax[2].set(xlabel="Predicted", ylabel="Observed", title="(c) RF confusion (threshold 0.5)")
    fig.tight_layout(); save(fig, "fig08_roc_pr_confusion")

    fig, ax = plt.subplots(figsize=(3.8, 3.6))
    for name, c in [("LogReg", C_NEUTRAL), ("RF", C_LOSS)]:
        b = pd.qcut(oof[name], 10, duplicates="drop")
        g = pd.DataFrame({"p": oof[name], "y": y}).groupby(b, observed=True).mean()
        ax.plot(g.p, g.y, "o-", color=c, ms=4, label=LABEL[name])
    ax.plot([0, 1], [0, 1], "k:", lw=1); ax.legend(fontsize=7)
    ax.set(xlabel="Predicted P(loss)", ylabel="Observed loss rate", title="Calibration (deciles)")
    save(fig, "fig09_calibration")

    s = summ
    story.add(6, "So sánh các mô hình dự đoán lỗ",
        problem="RF dự đoán lỗ chính xác đến đâu so với mô hình đơn giản và luật tra biên theo sản phẩm?",
        approach="Dummy, Logistic Regression, Decision Tree (độ sâu 5), Random Forest và 'Margin rule' (luật miền kiến thức, không phải ML); CV 5 fold theo Order ID; AUC, PR-AUC, F1, recall, Brier.",
        finding=(f"AUC: RF {s.loc['RF','AUC_mean']:.3f}, LogReg {s.loc['LogReg','AUC_mean']:.3f}, Tree {s.loc['Tree','AUC_mean']:.3f}, "
                 f"Margin rule {s.loc['Lookup','AUC_mean']:.3f}. F1: RF {s.loc['RF','F1_mean']:.3f}, Margin rule {s.loc['Lookup','F1_mean']:.3f}. "
                 f"Brier RF {s.loc['RF','Brier_mean']:.3f} so với LogReg {s.loc['LogReg','Brier_mean']:.3f}."),
        new_problem="Các chênh lệch nhỏ này có thật hay chỉ do nhiễu của cách chia dữ liệu? Cần khoảng tin cậy.",
        evidence=["figures/fig07_model_comparison", "figures/fig08_roc_pr_confusion", "figures/fig09_calibration",
                  "tables/s06_cv_summary.csv"])


if __name__ == "__main__":
    run()
