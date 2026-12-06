"""S03 - Khám phá: yếu tố nào đi cùng với lỗ? (RQ1, mô tả)"""
import numpy as np
import matplotlib.pyplot as plt
import data_prep, story
from config import TAB, TARGET, C_LOSS, C_PROFIT, C_NEUTRAL
from viz_style import set_style, save, is_paper_output, paper_size


def run():
    set_style()
    df = data_prep.load_clean()
    g = df.groupby("DiscountBand", observed=True).agg(rate=(TARGET, "mean"), n=(TARGET, "size"))
    g.to_csv(TAB / "s03_loss_by_discount_band.csv")

    paper = is_paper_output()
    figsize = paper_size("fig02_loss_by_discount") if paper else (6, 3.4)
    layout = {"constrained_layout": True} if paper else {"layout": "tight"}
    fig, ax = plt.subplots(figsize=figsize, **layout)
    bars = ax.bar(g.index.astype(str), g.rate * 100, color=C_LOSS)
    for b, n in zip(bars, g.n):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"n={n:,}", ha="center", fontsize=6)
    ax.set(ylim=(0, 112), xlabel="Discount band", ylabel="Share of loss-making lines (%)",
           )
    save(fig, "fig02_loss_by_discount")

    p = df.pivot_table(index="Sub-Category", columns="DiscountBand", values=TARGET,
                       aggfunc="mean", observed=True) * 100
    p = p.loc[p.mean(axis=1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(6.4, 5))
    im = ax.imshow(p.values, cmap="Oranges", aspect="auto", vmin=0, vmax=100)
    ax.set_xticks(range(p.shape[1]), p.columns); ax.set_yticks(range(p.shape[0]), p.index); ax.grid(False)
    for i in range(p.shape[0]):
        for j in range(p.shape[1]):
            v = p.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, label="Loss rate (%)")
    ax.set(title="Loss rate (%) by sub-category and discount band")
    save(fig, "fig03_heatmap_subcat_discount")
    p.to_csv(TAB / "s03_loss_subcat_by_discount.csv")

    # Các yếu tố khác: loss rate theo Region, Segment, Ship Mode, Category
    facs = ["Region", "Segment", "Ship Mode", "Category"]
    fig, axes = plt.subplots(1, 4, figsize=(11, 3), sharex=True)
    rows = []
    for a, f in zip(axes, facs):
        t = df.groupby(f).agg(rate=(TARGET, "mean"), n=(TARGET, "size")).sort_values("rate")
        a.barh(t.index, t.rate * 100, color=C_NEUTRAL)
        a.set(title=f, xlim=(0, 40))
        for i, (r, n) in enumerate(zip(t.rate, t.n)):
            a.text(r * 100 + 0.5, i, f"{r:.0%} (n={n:,})", va="center", fontsize=7)
        rows += [dict(factor=f, level=lv, loss_rate=r, n=n) for lv, r, n in zip(t.index, t.rate, t.n)]
    axes[0].set_xlabel("Loss rate (%)")
    fig.tight_layout()
    save(fig, "fig04_other_factors")
    import pandas as pd
    other = pd.DataFrame(rows); other.to_csv(TAB / "s03_loss_other_factors.csv", index=False)
    spread = other.groupby("factor").loss_rate.agg(lambda s: s.max() - s.min())

    med = df.groupby("Region").agg(loss_rate=(TARGET, "mean"), mean_discount=("Discount", "mean"),
                                   share_disc_gt20=("Discount", lambda x: (x > 0.2).mean()))
    med2 = df.groupby("Category").agg(loss_rate=(TARGET, "mean"), mean_discount=("Discount", "mean"),
                                      mean_list_margin=("ListMargin", "mean"))
    med.to_csv(TAB / "s03_region_discount_link.csv"); med2.to_csv(TAB / "s03_category_margin_link.csv")
    hi, lo = med.loss_rate.idxmax(), med.loss_rate.idxmin()
    r0 = g.loc["0%", "rate"]; r30 = df[df.Discount > 0.2][TARGET].mean()
    story.add(3, "Khám phá các yếu tố đi cùng với lỗ",
        problem="Yếu tố nào (chiết khấu, sub-category, vùng, phân khúc, hình thức giao hàng) đi cùng với lỗ?",
        approach="So sánh tỷ lệ lỗ theo từng yếu tố, gắn n; heatmap Sub-Category x mức chiết khấu.",
        finding=(f"Chiết khấu = 0%: {r0:.0%} lỗ; chiết khấu > 20%: {r30:.0%} lỗ. "
                 f"Độ chênh tỷ lệ lỗ giữa mức cao nhất và thấp nhất: Region {spread['Region']*100:.0f} điểm %, Category {spread['Category']*100:.0f}, "
                 f"Ship Mode {spread['Ship Mode']*100:.0f}, Segment {spread['Segment']*100:.0f}. "
                 f"Vùng chênh lớn ({hi} {med.loss_rate[hi]:.0%} so với {lo} {med.loss_rate[lo]:.0%}) đi cùng chính sách chiết khấu: "
                 f"tỷ lệ dòng chiết khấu > 20% là {med.share_disc_gt20[hi]:.0%} ở {hi} so với {med.share_disc_gt20[lo]:.0%} ở {lo}."),
        new_problem="Khác biệt giữa vùng/category là nguyên nhân độc lập hay chỉ phản ánh chiết khấu và biên sản phẩm? Vì sao chiết khấu > 20% gần như luôn gây lỗ? Có cơ chế nào đứng sau (biên lợi nhuận của sản phẩm)?",
        evidence=["figures/fig02_loss_by_discount", "figures/fig03_heatmap_subcat_discount",
                  "figures/fig04_other_factors"])


if __name__ == "__main__":
    run()
