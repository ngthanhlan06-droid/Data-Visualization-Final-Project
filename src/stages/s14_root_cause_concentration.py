"""S14 - Nguyên nhân gốc: mất lợi nhuận tập trung ở đâu? (bản đồ rò rỉ lợi nhuận)"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import data_prep, story
from config import TAB, C_LOSS, C_PROFIT, C_NEUTRAL
from viz_style import set_style, save, is_paper_output, paper_size, panel_letter


def run():
    set_style()
    df = data_prep.load_clean()
    L = df[df.Profit < 0].assign(loss=lambda x: -x.Profit, dl=lambda x: x.Discount.round(2))
    total_loss = L.loss.sum()
    cells = L.groupby(["Sub-Category", "dl"]).agg(loss_usd=("loss", "sum"), lines=("loss", "size")).sort_values("loss_usd", ascending=False)
    cells["share"] = cells.loss_usd / total_loss
    cells["cum_share"] = cells.share.cumsum()
    cells.to_csv(TAB / "s14_loss_cells.csv")
    n50, n80, n90 = [int((cells.cum_share < q).sum() + 1) for q in (.5, .8, .9)]
    states = L.groupby("State").loss.sum().sort_values(ascending=False)
    states.to_csv(TAB / "s14_loss_by_state.csv")
    gross_gain = df.Profit[df.Profit > 0].sum(); net = df.Profit.sum()

    paper = is_paper_output()
    top = cells.head(16 if paper else 15)
    if paper:
        short_names = {
            "Binders": "Binders", "Machines": "Machines", "Tables": "Tables",
            "Bookcases": "Bookcases", "Chairs": "Chairs", "Phones": "Phones",
            "Furnishings": "Furnishings", "Storage": "Storage", "Appliances": "Appliances",
            "Supplies": "Supplies", "Accessories": "Accessories",
        }
        lab = [f"{short_names.get(a, a[:4])} @{int(d*100)}%" for a, d in top.index]
    else:
        short_names = {
            "Binders": "Bind", "Machines": "Mach", "Tables": "Tab",
            "Bookcases": "Book", "Chairs": "Chair", "Phones": "Phone",
            "Furnishings": "Furn", "Storage": "Stor", "Appliances": "Appl",
            "Supplies": "Suppl", "Accessories": "Acc",
        }
        lab = [f"{short_names.get(a, a[:4])} @{int(d*100)}%" for a, d in top.index]
    figsize = paper_size("fig20_profit_leak_map") if paper else (11.5, 4.4)
    layout = {"constrained_layout": True} if paper else {"layout": "tight"}
    if paper:
        fig, ax = plt.subplots(1, 2, figsize=figsize, gridspec_kw={"width_ratios": [1.8, 1]}, **layout)
        positions = np.arange(len(top))
        ax[0].barh(positions, top.loss_usd.values / 1000, color=C_LOSS)
        ax[0].set_yticks(positions, lab, fontsize=6)
        ax[0].invert_yaxis()
        ax[0].set(xlabel="Gross loss ($k)")
        cumulative = ax[0].twiny()
        cumulative.plot(top.cum_share.values * 100, positions, color="black", marker="o",
                        markersize=3, linewidth=0.8)
        cumulative.axvline(80, color=C_NEUTRAL, linestyle=":", linewidth=0.8)
        cumulative.set(xlim=(0, 100), xlabel="Cumulative loss (%)")
        cumulative.grid(False)
        panel_letter(ax[0], "a", paper=True)
        s10 = states.head(10).sort_values()
        ax[1].barh(s10.index, s10.values / 1000, color=C_PROFIT)
        ax[1].set(xlabel="Gross loss ($k)")
        panel_letter(ax[1], "b", paper=True)
    else:
        fig, ax = plt.subplots(1, 2, figsize=figsize, gridspec_kw={"width_ratios": [1.6, 1]}, **layout)
        ax[0].bar(range(len(top)), top.loss_usd / 1000, color=C_LOSS)
        ax[0].set_xticks(range(len(top)), lab, rotation=55, ha="right", fontsize=6)
        ax[0].set(ylabel="Gross loss (USD thousand)")
        a2 = ax[0].twinx(); a2.plot(range(len(top)), top.cum_share * 100, color="k", marker="o", ms=3)
        a2.set(ylim=(0, 105), ylabel="Cumulative share of loss (%)"); a2.grid(False)
        a2.axhline(80, color=C_NEUTRAL, ls=":", lw=1)
        s10 = states.head(10).sort_values()
        ax[1].barh(s10.index, s10 / 1000, color=C_PROFIT)
        ax[1].set(xlabel="Gross loss (USD thousand)")
    save(fig, "fig20_profit_leak_map")
    story.add(14, "Bản đồ rò rỉ lợi nhuận: sửa ở đâu trước?",
        problem="Lỗ tập trung ở những ô nào (Sub-Category x mức chiết khấu) và ở đâu về địa lý, để sửa đúng chỗ trước?",
        approach="Gộp tổng lỗ USD theo ô (Sub-Category, mức chiết khấu làm tròn 1%), xếp giảm dần, tính tỷ lệ tích lũy (Pareto); thêm tổng lỗ theo bang.",
        finding=(f"Tổng lỗ gộp {total_loss:,.0f} USD, bằng {total_loss/gross_gain:.0%} lãi gộp ({gross_gain:,.0f} USD) và {total_loss/net:.0%} lãi ròng ({net:,.0f} USD). "
                 f"Chỉ {n50}/{len(cells)} ô gây 50% tổng lỗ, {n80} ô gây 80%, {n90} ô gây 90%. "
                 f"Ô lỗ nhất: {lab[0]} ({top.loss_usd.iloc[0]:,.0f} USD), {lab[1]} ({top.loss_usd.iloc[1]:,.0f} USD), {lab[2]} ({top.loss_usd.iloc[2]:,.0f} USD). "
                 f"Bang lỗ nhiều nhất: {states.index[0]} ({states.iloc[0]/total_loss:.0%} tổng lỗ), {states.index[1]}, {states.index[2]}."),
        new_problem="Làm sao biến mô hình thành quy tắc ngắn gọn, kiểm tra được, mà quản lý có thể áp dụng, và nó có đáng giá trên dữ liệu tương lai không?",
        evidence=["figures/fig20_profit_leak_map", "tables/s14_loss_cells.csv", "tables/s14_loss_by_state.csv"])


if __name__ == "__main__":
    run()
