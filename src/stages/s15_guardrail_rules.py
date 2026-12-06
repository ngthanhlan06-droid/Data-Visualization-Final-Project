"""S15 - Từ rừng ngẫu nhiên đến quy tắc: cây quyết định thay thế (surrogate) và bảng trần chiết khấu."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.metrics import roc_auc_score, r2_score
from sklearn.tree import DecisionTreeRegressor, plot_tree, export_text
import data_prep, story
from ml import make_models, splitter
from config import TAB, OOF, TARGET, PLAN_NUM, PLAN_CAT, SEED, C_LOSS, C_PROFIT, C_NEUTRAL, C_ACCENT
from viz_style import set_style, save, is_paper_output, paper_size, panel_letter


def outcome(flag, d):
    lu, gu = -d.Profit[d.Profit < 0].sum(), d.Profit[d.Profit > 0].sum()
    return dict(flagged_pct=flag.mean(), loss_captured=-d.Profit[flag & (d.Profit < 0)].sum() / lu,
                profit_forgone=d.Profit[flag & (d.Profit > 0)].sum() / gu, net_usd=-d.Profit[flag].sum())


def caps_from(train, q):
    return train.groupby("Sub-Category").ListMargin.quantile(q)


def run():
    set_style()
    df = data_prep.load_clean()
    rf_p = pd.read_csv(OOF)["p_RF"].values          # xác suất lỗ out-of-fold của RF
    X = pd.get_dummies(df[["Discount", "UnitListPrice", "Quantity", "Sub-Category"]], columns=["Sub-Category"], dtype=float)
    X.columns = [c.replace("Sub-Category_", "SubCat=") for c in X.columns]
    y = df[TARGET].values
    # (a) cây quyết định nông 'dịch' xác suất lỗ của RF thành quy tắc: lá = mức rủi ro trung bình
    rows = []
    for depth in (2, 3, 4):
        r2, auc = [], []
        for tr, te in splitter().split(X, y, df["Order ID"].values):
            t = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=50, random_state=SEED).fit(X.iloc[tr], rf_p[tr])
            q = t.predict(X.iloc[te])
            r2.append(r2_score(rf_p[te], q)); auc.append(roc_auc_score(y[te], q))
        rows.append(dict(depth=depth, fidelity_R2_vs_RF=np.mean(r2), AUC_vs_truth=np.mean(auc)))
    sur = pd.DataFrame(rows); sur.to_csv(TAB / "s15_surrogate_tree.csv", index=False)
    tree = DecisionTreeRegressor(max_depth=3, min_samples_leaf=50, random_state=SEED).fit(X, rf_p)
    (TAB / "s15_tree_rules.txt").write_text(export_text(tree, feature_names=list(X.columns), decimals=2), encoding="utf-8")
    if not is_paper_output():
        fig, ax = plt.subplots(figsize=(11, 4.6), layout="tight")
        plot_tree(tree, feature_names=list(X.columns), filled=True, impurity=False, fontsize=6, ax=ax, precision=2)
        ax.set_title("Depth-3 surrogate tree")
        save(fig, "fig21_surrogate_tree")
    s3 = sur[sur.depth == 3].iloc[0]

    # (b) bảng trần chiết khấu theo Sub-Category: chọn q trên 2016 (học từ 2014-2015), kiểm tra trên 2017 (học từ 2014-2016)
    tr1, va = df[df.OrderYear <= 2015], df[df.OrderYear == 2016]
    qs = [0.1, 0.25, 0.5, 0.75]
    val = {q: outcome(va.Discount > va["Sub-Category"].map(caps_from(tr1, q)), va)["net_usd"] for q in qs}
    q_best = max(val, key=val.get)
    tr, te = df[df.OrderYear <= 2016], df[df.OrderYear == 2017]
    cap = caps_from(tr, q_best)
    cap_tab = pd.DataFrame({"cap_discount_pct": (cap * 100).round(0), "n_train_lines": tr.groupby("Sub-Category").size()}).sort_values("cap_discount_pct")
    cap_tab.to_csv(TAB / "s15_guardrail_caps.csv")
    res = {
        "Flat cap 20%": outcome(te.Discount > 0.20, te),
        f"Sub-category cap (q={q_best})": outcome(te.Discount > te["Sub-Category"].map(cap), te)}
    cols = PLAN_NUM + PLAN_CAT
    rf = clone(make_models(PLAN_NUM, PLAN_CAT)["RF"]).fit(tr[cols], tr[TARGET])
    res["Random Forest (0.5)"] = outcome(rf.predict_proba(te[cols])[:, 1] >= 0.5, te)
    r = pd.DataFrame(res).T; r.to_csv(TAB / "s15_guardrail_test2017.csv")
    lu = -te.Profit[te.Profit < 0].sum()

    if not is_paper_output():
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), layout="tight")
        names = list(r.index)
        ax[0].bar(names, r.loss_captured * 100, color=[C_NEUTRAL, C_ACCENT, C_LOSS])
        for i, (a, b) in enumerate(zip(r.loss_captured, r.profit_forgone)):
            ax[0].text(i, a * 100 + 1, f"{a:.0%} captured\n{b:.1%} forgone", ha="center", fontsize=6)
        ax[0].set(ylim=(0, 118), ylabel="2017 loss captured (%)")
        plt.setp(ax[0].get_xticklabels(), rotation=12, ha="right", fontsize=6)
        ax[1].barh(cap_tab.index, cap_tab.cap_discount_pct, color=C_PROFIT)
        ax[1].axvline(20, color=C_LOSS, ls="--", lw=1)
        ax[1].set(xlabel="Maximum discount (%)")
        save(fig, "fig22_guardrail")
    else:
        figsize = paper_size("fig21_fig22_surrogate_guardrail")
        fig = plt.figure(figsize=figsize, constrained_layout=True)
        gs = fig.add_gridspec(3, 2, height_ratios=[0.8, 0.08, 1.9], width_ratios=[1.15, 1])
        ax_a = fig.add_subplot(gs[:, 0])
        ax_b = fig.add_subplot(gs[0, 1])
        ax_c = fig.add_subplot(gs[2, 1])

        display_features = [
            "Discount" if c == "Discount" else
            "Price" if c == "UnitListPrice" else
            "Qty" if c == "Quantity" else
            f"SC:{c.removeprefix('SubCat=')[:3]}"
            for c in X.columns
        ]

        model_tree = tree.tree_
        leaf_count = model_tree.n_leaves
        x_by_node = {}
        leaf_index = 0

        def place_nodes(node):
            nonlocal leaf_index
            left = model_tree.children_left[node]
            right = model_tree.children_right[node]
            if left == right:
                x_by_node[node] = (leaf_index + 0.5) / leaf_count
                leaf_index += 1
            else:
                left_x = place_nodes(left)
                right_x = place_nodes(right)
                x_by_node[node] = (left_x + right_x) / 2
            return x_by_node[node]

        place_nodes(0)
        max_depth = model_tree.max_depth
        y_by_depth = {
            depth: 0.88 - depth * (0.76 / max_depth)
            for depth in range(max_depth + 1)
        }

        def draw_nodes(node, depth):
            left = model_tree.children_left[node]
            right = model_tree.children_right[node]
            x = 0.04 + x_by_node[node] * 0.92
            y_pos = y_by_depth[depth]
            if left == right:
                label = f"n={model_tree.n_node_samples[node]}\nP={model_tree.value[node][0][0]:.2f}"
                ax_a.text(
                    x, y_pos, label, ha="center", va="center", fontsize=6,
                    bbox={"boxstyle": "square,pad=0.15", "facecolor": "white", "edgecolor": C_NEUTRAL},
                )
                return

            feature = display_features[model_tree.feature[node]]
            threshold = model_tree.threshold[node]
            ax_a.text(
                x, y_pos, f"{feature} ≤ {threshold:.2f}", ha="center", va="center", fontsize=6,
                bbox={"boxstyle": "square,pad=0.15", "facecolor": "white", "edgecolor": C_NEUTRAL},
            )
            for child in (left, right):
                child_x = 0.04 + x_by_node[child] * 0.92
                child_y = y_by_depth[depth + 1]
                ax_a.plot([x, child_x], [y_pos - 0.06, child_y + 0.06], color="black", linewidth=0.7)
                draw_nodes(child, depth + 1)

        ax_a.set_xlim(0, 1)
        ax_a.set_ylim(0, 1)
        ax_a.axis("off")
        draw_nodes(0, 0)
        panel_letter(ax_a, "a", paper=True)

        names = ["20% cap", "Subcat", "RF 0.5"]
        ax_b.bar(range(3), r.loss_captured.values * 100, color=[C_NEUTRAL, C_ACCENT, C_LOSS],
                 width=0.65)
        for i, (captured, forgone) in enumerate(zip(r.loss_captured, r.profit_forgone)):
            ax_b.text(i, captured * 100 + 2, f"{captured:.0%} caught\n{forgone:.1%} lost",
                      ha="center", fontsize=6)
        ax_b.set_xticks(range(3), names)
        ax_b.set_ylim(0, 118)
        ax_b.set_ylabel("2017 loss captured (%)")
        panel_letter(ax_b, "b", paper=True)

        ax_c.barh(cap_tab.index, cap_tab.cap_discount_pct, color=C_PROFIT)
        ax_c.tick_params(axis="y", labelsize=5.5)
        ax_c.axvline(20, color=C_LOSS, ls="--", lw=1)
        ax_c.set_xlabel("Max discount (%)")
        panel_letter(ax_c, "c", paper=True)
        fig.canvas.draw()
        panel_c_height_mm = ax_c.get_position().height * fig.get_figheight() * 25.4
        assert panel_c_height_mm >= 45, f"Panel c is only {panel_c_height_mm:.1f} mm tall"
        save(fig, "fig21_fig22_surrogate_guardrail")
    f20, fs, frf = r.iloc[0], r.iloc[1], r.iloc[2]
    story.add(15, "Quy tắc chiết khấu từ mô hình: cây quyết định thay thế và bảng trần",
        problem="Làm sao biến kết quả Random Forest thành quy tắc ngắn, kiểm tra được, và quy tắc đó có đáng giá trên năm chưa thấy (2017)?",
        approach=("(a) Cây quyết định nông học xác suất lỗ do RF dự đoán (surrogate), đo độ trung thực (R²) so với RF qua CV theo đơn. "
                  "(b) Bảng trần chiết khấu theo Sub-Category = phân vị q của biên niêm yết; q chọn trên 2016 (học từ 2014-2015), "
                  "bảng cuối học từ 2014-2016 và kiểm tra trên 2017; so với trần phẳng 20% và RF. Giả định: dòng vượt trần không được bán, bỏ qua ảnh hưởng nhu cầu."),
        finding=(f"Cây hồi quy độ sâu 3 tái tạo xác suất lỗ của RF với R² = {s3.fidelity_R2_vs_RF:.2f} (CV theo đơn), AUC so với thực tế {s3.AUC_vs_truth:.3f}. "
                 f"Năm 2017 (tổng lỗ gộp {lu:,.0f} USD): trần phẳng 20% bắt {f20.loss_captured:.0%} lỗ, bỏ lỡ {f20.profit_forgone:.1%} lãi, giá trị ròng {f20.net_usd:,.0f} USD; "
                 f"trần theo Sub-Category bắt {fs.loss_captured:.0%}, bỏ lỡ {fs.profit_forgone:.1%}, ròng {fs.net_usd:,.0f} USD; "
                 f"RF bắt {frf.loss_captured:.0%}, bỏ lỡ {frf.profit_forgone:.1%}, ròng {frf.net_usd:,.0f} USD."),
        new_problem="Đóng gói: hình giải thích cho người mới, dữ liệu cho Power BI, và chuỗi vấn đề cho paper/slide.",
        evidence=["figures/fig21_surrogate_tree", "figures/fig22_guardrail", "tables/s15_surrogate_tree.csv",
                  "tables/s15_tree_rules.txt", "tables/s15_guardrail_caps.csv", "tables/s15_guardrail_test2017.csv"])


if __name__ == "__main__":
    run()
