"""S16 - Hình khái niệm: sơ đồ quy trình và minh họa Random Forest cho người mới."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import plot_tree
import data_prep, story
from config import TARGET, SEED, C_LOSS, C_PROFIT, C_NEUTRAL, C_ACCENT
from viz_style import set_style, save, is_paper_output, paper_size, panel_letter
from diagram import box, arrow


def framework():
    fig, ax = plt.subplots(figsize=(11, 3.4)); ax.axis("off"); ax.set_xlim(0, 11); ax.set_ylim(0, 3.4)
    boxes = [("Superstore\n9,994 order lines", 0.1, C_NEUTRAL), ("Define target\nLoss = Profit < 0", 2.3, C_PROFIT),
             ("Mechanism check\nDiscount vs list margin", 4.5, C_PROFIT), ("Models (grouped CV)\nLogReg, Tree, RF,\nmargin rule", 6.7, C_LOSS),
             ("Evidence\nCI, cold-start, errors,\nrisk matrix, net value", 8.9, C_ACCENT)]
    for t, x, c in boxes:
        ax.add_patch(FancyBboxPatch((x, 1.2), 1.95, 1.3, boxstyle="round,pad=0.05", fc="white", ec=c, lw=2))
        ax.text(x + 0.975, 1.85, t, ha="center", va="center", fontsize=8.5)
    for x in (2.05, 4.25, 6.45, 8.65):
        ax.add_patch(FancyArrowPatch((x, 1.85), (x + 0.28, 1.85), arrowstyle="-|>", mutation_scale=14, color="k"))
    ax.text(5.5, 0.55, "Inputs known at planning time: product, quantity, list price, planned discount, region, segment, month.   "
            "Never in X: Profit, ProfitMargin, ListMargin.", ha="center", fontsize=8, color=C_LOSS)
    ax.text(5.5, 3.05, "Each step raises the next question (see docs/PROBLEM_FLOW.md)", ha="center", fontsize=10)
    save(fig, "fig18_framework")


def architecture():
    if not is_paper_output():
        fig, ax = plt.subplots(figsize=(12, 4.6), layout="tight")
        ax.axis("off"); ax.set_xlim(0, 12); ax.set_ylim(0, 4.6)
        box(ax, 0.1, 2.4, 2.1, 1.7, "1. Planning inputs\nSales, Quantity\nDiscount, UnitListPrice\nMonth, Category\nSub-Cat, Segment, Region", C_NEUTRAL, fs=6)
        box(ax, 2.7, 2.4, 1.9, 1.7, "2. Preprocess\nNumeric: pass through\nCategorical: one-hot", C_PROFIT, fs=6)
        box(ax, 5.1, 2.4, 2.4, 1.7, "3. Random Forest\n300 bootstrap trees\nrandom feature subsets\nP(loss) = vote share", C_LOSS, fs=6)
        box(ax, 8.0, 3.2, 3.9, 0.95, "4a. Decision\nFlag P(loss) ≥ threshold", C_ACCENT, fs=6)
        box(ax, 8.0, 2.05, 3.9, 0.95, "4b. Explain\nPermutation + depth-3 surrogate", C_ACCENT, fs=6)
        for x1, x2 in [(2.25, 2.65), (4.65, 5.05)]:
            arrow(ax, x1, 3.25, x2, 3.25)
        arrow(ax, 7.55, 3.5, 7.95, 3.65); arrow(ax, 7.55, 3.0, 7.95, 2.6)
        box(ax, 0.1, 0.2, 11.8, 1.3, "Validation\nGrouped 5-fold CV by Order ID  |  Bootstrap 95% AUC-CI\n"
            "Cold-start by Product ID  |  Time: train 2014-2016, test 2017\nBaselines: Dummy, LogReg, Tree, discount cap, margin rule", C_PROFIT, fs=6)
        arrow(ax, 6.3, 2.35, 6.3, 1.55, C_PROFIT)
        ax.text(0.01, 0.98, "a", transform=ax.transAxes, fontsize=8, fontweight="bold", va="top")
        save(fig, "fig23_architecture")
        return

    figsize = paper_size("fig23_architecture")
    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    ax.axis("off"); ax.set_xlim(0, 12); ax.set_ylim(0, 3.9)
    labels = [
        ("Planning inputs\nSales, quantity, discount\nList price, month\nProduct, region", C_NEUTRAL),
        ("Preprocess\nNumeric features\nOne-hot categories", C_PROFIT),
        ("Random Forest\n300 trees\nP(loss) vote share", C_LOSS),
        ("Decision + explain\nRisk flag\nPermutation, surrogate", C_ACCENT),
    ]
    x_positions = [0.2, 3.15, 6.1, 9.05]
    for (label, color), x in zip(labels, x_positions):
        box(ax, x, 2.15, 2.55, 1.05, label, color, fs=7)
    for x in (2.78, 5.73, 8.68):
        arrow(ax, x, 2.68, x + 0.28, 2.68)
    box(ax, 0.2, 0.2, 11.5, 1.48,
        "Validation\nGrouped 5-fold CV by Order ID\nBootstrap 95% AUC CI\n"
        "Cold-start by product\nTemporal test: train 2014-16, test 2017",
        C_PROFIT, fs=7)
    arrow(ax, 7.4, 2.05, 7.4, 1.75, C_PROFIT)
    save(fig, "fig23_architecture")


def rf_explainer(df):
    feats = ["Discount", "UnitListPrice", "Quantity"]
    X, y = df[feats], df[TARGET]
    rf = RandomForestClassifier(n_estimators=50, max_depth=2, min_samples_leaf=40, random_state=SEED).fit(X, y)
    if is_paper_output():
        cand = df[(df["Sub-Category"] == "Chairs") & (df.Discount == 0.3)
                  & (df.UnitListPrice.round() == 51) & (df.Loss == 1)]
    else:
        cand = df[(df.Discount == 0.3) & (df.Loss == 1)]
    ex = cand.iloc[0]
    xrow = ex[feats].to_frame().T.astype(float)
    votes = [int(t.predict(xrow.values)[0]) for t in rf.estimators_]
    if not is_paper_output():
        fig = plt.figure(figsize=(12, 5.2), layout="tight")
        for i in range(3):
            a = fig.add_subplot(2, 3, i + 1)
            plot_tree(rf.estimators_[i], feature_names=feats, class_names=["P", "L"], filled=True, impurity=False,
                      proportion=False, fontsize=6, ax=a)
            a.text(-0.08, 1.02, chr(97 + i), transform=a.transAxes, fontsize=8, fontweight="bold", va="bottom")
            a.text(1.02, 1.02, "L" if votes[i] else "P", transform=a.transAxes, fontsize=6, ha="right", va="bottom")
        a = fig.add_subplot(2, 1, 2)
        n_loss = sum(votes)
        a.barh(["50 trees vote"], [len(votes) - n_loss], color=C_PROFIT, label="Profit")
        a.barh(["50 trees vote"], [n_loss], left=[len(votes) - n_loss], color=C_LOSS, label="Loss")
        a.axvline(25, color="k", ls=":")
        a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=2, fontsize=6)
        a.grid(False)
        a.text(-0.03, 1.02, "d", transform=a.transAxes, fontsize=8, fontweight="bold", va="bottom")
        a.set(xlim=(0, 50), xlabel=f"Example: {ex['Sub-Category']}, 30% discount, "
              f"{n_loss}/50 Loss (P={n_loss/50:.2f})")
        save(fig, "fig19_rf_explainer")
        return n_loss

    figsize = paper_size("fig19_rf_explainer")
    fig = plt.figure(figsize=figsize, constrained_layout=True)
    grid = fig.add_gridspec(2, 3, height_ratios=[2.5, 1])

    def draw_tree(ax, estimator):
        tree = estimator.tree_
        feature_names = {"Discount": "Discount", "UnitListPrice": "List price", "Quantity": "Quantity"}
        x_positions = {0: 0.5, 1: 0.25, 2: 0.75}

        def place(node, depth, x):
            left = tree.children_left[node]
            right = tree.children_right[node]
            y = {0: 0.78, 1: 0.43, 2: 0.10}[depth]
            if left == right:
                predicted = estimator.classes_[int(np.argmax(tree.value[node][0]))]
                text = "Loss" if predicted == 1 else "Profit"
                color = C_LOSS if predicted == 1 else C_PROFIT
                ax.text(x, y, text, ha="center", va="center", fontsize=6, color="white",
                        bbox={"boxstyle": "round,pad=0.25", "facecolor": color, "edgecolor": color})
                return
            feature = feature_names[feats[tree.feature[node]]]
            threshold = tree.threshold[node]
            text = f"{feature} ≤ {threshold:.2f}"
            ax.text(x, y, text, ha="center", va="center", fontsize=6,
                    bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": C_NEUTRAL})
            child_y = {1: 0.43, 2: 0.10}[depth + 1]
            for child, child_x in ((left, x - 0.25 / (depth + 1)), (right, x + 0.25 / (depth + 1))):
                ax.plot([x, child_x], [y - 0.08, child_y + 0.08], color=C_NEUTRAL, lw=0.7)
                place(child, depth + 1, child_x)

        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
        place(0, 0, x_positions[0])

    for i in range(3):
        a = fig.add_subplot(grid[0, i])
        draw_tree(a, rf.estimators_[i])
        panel_letter(a, chr(97 + i), paper=True)
    a = fig.add_subplot(grid[1, :])
    n_loss = sum(votes)
    a.barh(["50 trees"], [len(votes) - n_loss], color=C_PROFIT, label="Profit")
    a.barh(["50 trees"], [n_loss], left=[len(votes) - n_loss], color=C_LOSS, label="Loss")
    a.text((len(votes) - n_loss) / 2, 0, f"{len(votes) - n_loss} Profit", ha="center", va="center",
           fontsize=6, color="white")
    a.text(len(votes) - n_loss + n_loss / 2, 0, f"{n_loss} Loss", ha="center", va="center",
           fontsize=6, color="white")
    a.axvline(25, color="k", ls=":")
    a.grid(False)
    panel_letter(a, "d", paper=True)
    a.set(xlim=(0, 50), xlabel=f"Chairs, 30% discount, list price $51, {n_loss}/50 Loss (P={n_loss/50:.2f})")
    save(fig, "fig19_rf_explainer")
    return n_loss


def run():
    set_style()
    df = data_prep.load_clean()
    framework(); architecture(); n = rf_explainer(df)
    story.add(16, "Hình khái niệm cho người đọc mới",
        problem="Làm sao giải thích quy trình và Random Forest cho người chưa biết kỹ thuật này?",
        approach="Sơ đồ quy trình (framework figure) và minh họa RF: nhiều cây nông, mỗi cây bỏ phiếu cho một dòng hàng thật; xác suất = tỷ lệ phiếu 'Loss'.",
        finding=f"Ví dụ minh họa: {n}/50 cây bỏ phiếu 'Loss' cho một dòng hàng thật (mô hình rút gọn 3 biến, chỉ để minh họa).",
        new_problem="Đóng gói bằng chứng thành bảng dữ liệu cho Power BI, paper và slide.",
        evidence=["figures/fig18_framework", "figures/fig23_architecture", "figures/fig19_rf_explainer"])


if __name__ == "__main__":
    run()
