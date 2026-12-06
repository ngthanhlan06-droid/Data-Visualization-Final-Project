"""S04 - Cơ chế: lỗ <=> Discount > biên lợi nhuận niêm yết của sản phẩm."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import data_prep, story
from config import TAB, TARGET, C_LOSS, C_PROFIT, C_NEUTRAL
from viz_style import set_style, save, is_paper_output, paper_size


def run():
    set_style()
    df = data_prep.load_clean()
    ident = ((df.Discount > df.ListMargin) == (df[TARGET] == 1)).mean()
    sub = df.groupby("Sub-Category").ListMargin.agg(["mean", "std", "min", "max"]).sort_values("mean")
    sub.to_csv(TAB / "s04_list_margin_by_subcategory.csv")
    pm = df.groupby("Product ID").ListMargin.agg(["count", "std"])
    multi = pm[pm["count"] > 1]
    prod_const = (multi["std"].fillna(0) < 0.01).mean()
    share_low = (df.ListMargin <= 0.2).mean()

    paper = is_paper_output()
    figsize = paper_size("fig05_list_margin") if paper else (6.4, 4.8)
    layout = {"constrained_layout": True} if paper else {"layout": "tight"}
    fig, ax = plt.subplots(figsize=figsize, **layout)
    order = list(sub.index)
    for i, s in enumerate(order):
        v = df.loc[df["Sub-Category"] == s, "ListMargin"].values
        ax.scatter(v * 100, np.full(len(v), i) + np.random.default_rng(1).uniform(-.25, .25, len(v)),
                   s=4, alpha=.25, color=C_PROFIT)
    ax.axvline(20, color=C_LOSS, ls="--", lw=1.5)
    ax.text(20.8, len(order) - 0.6, "20%", color=C_LOSS, fontsize=6)
    ax.set_yticks(range(len(order)), order)
    ax.set(xlabel="List margin = profit margin at full price (%)",
           )
    save(fig, "fig05_list_margin")
    story.add(4, "Cơ chế: biên lợi nhuận niêm yết và chiết khấu",
        problem="Vì sao chiết khấu cao gây lỗ? Đó là quy luật hay chỉ là tương quan?",
        approach=("Suy ra biên niêm yết của mỗi dòng: ListMargin = (ListSales - Cost) / ListSales, với Cost = Sales - Profit, "
                  "ListSales = Sales / (1 - Discount). Kiểm tra: lỗ <=> Discount > ListMargin; và biên có ổn định theo sản phẩm không."),
        finding=(f"Quy tắc 'Discount > ListMargin' khớp nhãn lỗ ở {ident:.1%} số dòng. "
                 f"Biên gần như cố định theo sản phẩm ({prod_const:.0%} sản phẩm xuất hiện nhiều lần có độ lệch chuẩn < 1 điểm %). "
                 f"{share_low:.0%} dòng thuộc sản phẩm có biên <= 20%, nên chiết khấu 20% đã đủ xóa lãi. "
                 f"Biên thấp nhất ở {', '.join(sub.index[:3])}."),
        new_problem=("Nếu lỗ gần như là quy luật số học, ML còn cần để làm gì? "
                     "Cần so sánh RF với một luật tra biên theo sản phẩm, và kiểm chứng trên sản phẩm chưa từng thấy (cold-start). "
                     "Trước hết phải thiết kế cách đánh giá không bị rò rỉ."),
        evidence=["figures/fig05_list_margin", "tables/s04_list_margin_by_subcategory.csv"])


if __name__ == "__main__":
    run()
