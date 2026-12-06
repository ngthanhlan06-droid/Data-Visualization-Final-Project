"""S02 - Định nghĩa 'lỗ' và đo quy mô vấn đề."""
import numpy as np
import matplotlib.pyplot as plt
import data_prep, story
from config import TAB, TARGET, C_LOSS, C_PROFIT, C_NEUTRAL
from viz_style import set_style, save


def run():
    set_style()
    df = data_prep.load_clean()
    loss_usd = -df.loc[df.Profit < 0, "Profit"].sum()
    gain_usd = df.loc[df.Profit > 0, "Profit"].sum()
    by_sub = (df.assign(L=np.where(df.Profit < 0, -df.Profit, 0))
                .groupby("Sub-Category").agg(loss_usd=("L", "sum"), lines=(TARGET, "size"),
                                              loss_lines=(TARGET, "sum"), profit=("Profit", "sum"))
                .sort_values("loss_usd", ascending=False))
    by_sub["share_of_loss"] = by_sub.loss_usd / loss_usd
    by_sub.to_csv(TAB / "s02_loss_by_subcategory.csv")
    top3 = by_sub.head(3)

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].hist(df["Profit"], bins=np.linspace(-1000, 1000, 81), color=C_NEUTRAL)
    ax[0].axvline(0, color="k", lw=1)
    ax[0].set(xlabel="Profit per order line (USD), clipped to [-1000, 1000]", ylabel="Order lines",
              title=f"(a) {df[TARGET].mean():.1%} of lines lose money (n={len(df):,})")
    s = by_sub.sort_values("loss_usd")
    ax[1].barh(s.index, s.loss_usd / 1000, color=C_LOSS)
    ax[1].set(xlabel="Gross loss (USD thousand)", title="(b) Where the money is lost")
    fig.tight_layout()
    save(fig, "fig01_define_loss")
    story.add(2, "Định nghĩa nhãn lỗ và quy mô vấn đề",
        problem="Thế nào là 'lỗ' và nó nghiêm trọng đến mức nào?",
        approach="Nhãn Loss = 1 nếu Profit < 0 trên từng dòng hàng; đo tỷ lệ dòng lỗ, tổng USD lỗ, và mức tập trung theo Sub-Category.",
        finding=(f"{df[TARGET].mean():.1%} dòng lỗ ({int(df[TARGET].sum()):,} dòng); tổng lỗ gộp {loss_usd:,.0f} USD "
                 f"so với tổng lãi gộp {gain_usd:,.0f} USD ({loss_usd/gain_usd:.0%}). "
                 f"3 sub-category lỗ nhiều nhất ({', '.join(top3.index)}) chiếm {top3.share_of_loss.sum():.0%} tổng lỗ."),
        new_problem="Những yếu tố nào đi kèm với các dòng lỗ này? (khám phá từng yếu tố)",
        evidence=["figures/fig01_define_loss", "tables/s02_loss_by_subcategory.csv"])


if __name__ == "__main__":
    run()
