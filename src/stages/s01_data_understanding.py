"""S01 - Dữ liệu có đủ để trả lời câu hỏi nghiên cứu không?"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import data_prep, story
from config import TAB, TARGET, C_LOSS, C_PROFIT, C_NEUTRAL, C_ACCENT
from diagram import box, arrow
from viz_style import set_style, save, is_paper_output, paper_size, panel_letter


def profile_figure(raw, df):
    paper = is_paper_output()
    if paper:
        fig = plt.figure(figsize=paper_size("fig00_data_profile"), constrained_layout=True)
        grid = fig.add_gridspec(2, 6)
        axes = [
            fig.add_subplot(grid[0, 0:2]),
            fig.add_subplot(grid[0, 2:4]),
            fig.add_subplot(grid[0, 4:6]),
            fig.add_subplot(grid[1, 0:3]),
            fig.add_subplot(grid[1, 3:6]),
        ]
        discount = raw["Discount"].value_counts().sort_index()
        axes[0].bar([f"{int(x * 100)}" for x in discount.index], discount.values, color=C_PROFIT)
        axes[0].set(xlabel="Discount (%)", ylabel="Order lines")

        axes[1].hist(np.log10(raw["Sales"]), bins=40, color=C_NEUTRAL)
        axes[1].set(xlabel="Sales (log10 USD)", ylabel="Order lines")

        quantity = raw["Quantity"].value_counts().sort_index()
        axes[2].bar(quantity.index, quantity.values, color=C_ACCENT)
        axes[2].set(xlabel="Quantity (units)", ylabel="Order lines")

        yearly = df.groupby(["OrderYear", "Category"]).size().unstack()
        bottom = np.zeros(len(yearly))
        for category, color in zip(yearly.columns, [C_PROFIT, C_LOSS, C_ACCENT]):
            axes[3].bar(yearly.index.astype(str), yearly[category], bottom=bottom,
                        label=category, color=color)
            bottom += yearly[category].values
        axes[3].set(ylabel="Order lines")
        axes[3].legend(fontsize=6)

        region = raw["Region"].value_counts().sort_values()
        axes[4].barh(region.index, region.values, color=C_NEUTRAL)
        axes[4].set(xlabel="Order lines")
        for ax, label in zip(axes, "abcde"):
            panel_letter(ax, label, paper=True)
    else:
        fig, ax = plt.subplots(2, 3, figsize=(11, 6), layout="tight")
        a = ax[0, 0]; a.axis("off")
        rows = [("Rows x columns", f"{len(raw):,} x {raw.shape[1]}"), ("Order lines / orders", f"{len(raw):,} / {raw['Order ID'].nunique():,}"),
                ("Products / customers", f"{raw['Product ID'].nunique():,} / {raw['Customer ID'].nunique():,}"),
                ("Period", f"{df['Order Date'].min():%b %Y} - {df['Order Date'].max():%b %Y}"),
                ("Missing values", f"{int(raw.isna().sum().sum())}"), ("Duplicate rows", f"{int(raw.duplicated().sum())}"),
                ("Returns column", "absent")]
        for i, (k, v) in enumerate(rows):
            a.text(0.0, 0.92 - i * 0.13, k, fontsize=6, color=C_NEUTRAL)
            a.text(1.0, 0.92 - i * 0.13, v, fontsize=6, ha="right", weight="bold",
                   color=C_LOSS if k == "Returns column" else "black")
        d = raw["Discount"].value_counts().sort_index()
        ax[0, 1].bar([f"{int(x*100)}%" for x in d.index], d.values, color=C_PROFIT)
        ax[0, 1].set(ylabel="Order lines")
        plt.setp(ax[0, 1].get_xticklabels(), fontsize=6, rotation=60)
        ax[0, 2].hist(np.log10(raw["Sales"]), bins=40, color=C_NEUTRAL)
        ax[0, 2].set(xlabel="log10(Sales, USD)", ylabel="Order lines")
        q = raw["Quantity"].value_counts().sort_index()
        ax[1, 0].bar(q.index, q.values, color=C_ACCENT)
        ax[1, 0].set(xlabel="Units", ylabel="Order lines")
        y = df.groupby(["OrderYear", "Category"]).size().unstack()
        bottom = np.zeros(len(y))
        for c, col in zip(y.columns, [C_PROFIT, C_LOSS, C_ACCENT]):
            ax[1, 1].bar(y.index.astype(str), y[c], bottom=bottom, label=c, color=col)
            bottom += y[c].values
        ax[1, 1].set(ylabel="Order lines")
        ax[1, 1].legend(fontsize=6)
        r = raw["Region"].value_counts().sort_values()
        ax[1, 2].barh(r.index, r.values, color=C_NEUTRAL)
        ax[1, 2].set(xlabel="Order lines")
    save(fig, "fig00_data_profile")


def preparation_figure():
    fig, ax = plt.subplots(figsize=(11.5, 4)); ax.axis("off"); ax.set_xlim(0, 11.5); ax.set_ylim(0, 4)
    steps = [("Raw CSV\n9,994 x 21", C_NEUTRAL), ("Parse dates\n(month/day/year)\nfix postal code", C_PROFIT),
             ("Label\nLoss = Profit < 0", C_LOSS), ("Derive\nUnitListPrice,\nShipDays, OrderMonth,\nListMargin", C_PROFIT),
             ("Assign roles\nPLAN inputs vs\nnever-in-X", C_ACCENT), ("Split\ngrouped CV\nby Order ID", C_NEUTRAL)]
    for i, (t, c) in enumerate(steps):
        x = 0.1 + i * 1.9
        box(ax, x, 2.3, 1.6, 1.2, t, c, fs=7)
        if i < len(steps) - 1:
            arrow(ax, x + 1.6, 2.9, x + 1.88, 2.9)
    box(ax, 0.1, 0.3, 5.3, 1.3, "PLAN inputs (known when promotions are planned)\nSales, Quantity, Discount (planned), UnitListPrice,\nOrderMonth, Category, Sub-Category, Segment, Region", C_ACCENT, fs=8)
    box(ax, 5.9, 0.3, 5.4, 1.3, "Recorded but NOT planning-time or label-derived\nShip Mode, ShipDays (only after ordering)  |  RQ1 only\nProfit, ProfitMargin, ListMargin  |  never in X (leakage)", C_LOSS, fs=8)
    arrow(ax, 8.4, 2.25, 4.2, 1.65, C_ACCENT); arrow(ax, 8.5, 2.25, 8.5, 1.65, C_LOSS)
    ax.set_title("Data preparation: row count stays 9,994 (no rows dropped)", fontsize=11)
    save(fig, "fig00b_data_preparation")


def run():
    set_style()
    TAB.mkdir(parents=True, exist_ok=True)
    raw = data_prep.load_raw()
    df = data_prep.build()
    q = pd.DataFrame({"dtype": raw.dtypes.astype(str), "n_missing": raw.isna().sum(),
                      "n_unique": raw.nunique()})
    q.to_csv(TAB / "s01_data_quality.csv")
    needed = {"Profit": "nhãn lỗ/lãi", "Discount": "yếu tố khuyến mãi", "Quantity": "số lượng",
              "Returns": "trả hàng (RQ gốc)"}
    avail = {k: (k in raw.columns) for k in needed}
    pd.DataFrame({"column": list(needed), "purpose": list(needed.values()),
                  "available": list(avail.values())}).to_csv(TAB / "s01_rq_requirements.csv", index=False)
    profile_figure(raw, df); preparation_figure()
    n_ord, n_prod = raw["Order ID"].nunique(), raw["Product ID"].nunique()
    story.add(1, "Hiểu dữ liệu và kiểm tra tính khả thi của RQ",
        problem="Dữ liệu có đủ biến để trả lời RQ không (Profit, Discount, Quantity, Returns)?",
        approach="Rà soát cột, giá trị thiếu, trùng lặp, phạm vi thời gian; đối chiếu với danh sách biến mà RQ cần.",
        finding=(f"{len(raw):,} dòng, {n_ord:,} đơn, {n_prod:,} sản phẩm, "
                 f"{df['Order Date'].min():%Y-%m-%d} đến {df['Order Date'].max():%Y-%m-%d}; "
                 f"thiếu {int(raw.isna().sum().sum())} giá trị, trùng {int(raw.duplicated().sum())} dòng. "
                 f"Có Profit/Discount/Quantity; KHÔNG có Returns nên phần trả hàng bị loại khỏi phạm vi."),
        new_problem="Thế nào là một giao dịch 'lỗ', và quy mô của vấn đề lớn đến đâu?",
        evidence=["figures/fig00_data_profile", "figures/fig00b_data_preparation", "tables/s01_data_quality.csv", "tables/s01_rq_requirements.csv"])


if __name__ == "__main__":
    run()
