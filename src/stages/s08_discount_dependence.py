"""S08 - Mô hình phụ thuộc Discount đến mức nào?"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import data_prep, story
from ml import make_models, run_cv, summarise
from config import TAB, TARGET, PLAN_NUM, PLAN_CAT, C_LOSS, C_PROFIT, C_NEUTRAL, C_ACCENT
from viz_style import set_style, save, is_paper_output, paper_size, panel_letter


def run():
    set_style()
    df = data_prep.load_clean()
    g = df["Order ID"].values
    # Bỏ cả Discount lẫn Sales: Discount = 1 - Sales/(UnitListPrice x Quantity) nên Sales làm lộ Discount
    num_nd = [c for c in PLAN_NUM if c not in ("Discount", "Sales")]
    res_nd, _ = run_cv(df, {k: v for k, v in make_models(num_nd, PLAN_CAT).items() if k != "Dummy"}, num_nd + PLAN_CAT, g)
    s_nd = summarise(res_nd, ["LogReg", "Tree", "RF"])
    s_nd.to_csv(TAB / "s08_no_discount.csv")
    leak = df.assign(DiscountRecovered=1 - df.Sales / (df.UnitListPrice * df.Quantity))
    recov = np.abs(leak.DiscountRecovered - leak.Discount).max()

    zone = df[(df.Discount > 0) & (df.Discount <= 0.2)].reset_index(drop=True)
    cols = PLAN_NUM + PLAN_CAT + ["Product ID", "ListMargin"]
    res_z, _ = run_cv(zone, {k: v for k, v in make_models(PLAN_NUM, PLAN_CAT, with_lookup=True).items() if k != "Dummy"},
                      cols, zone["Order ID"].values)
    s_z = summarise(res_z, ["LogReg", "Tree", "RF", "Lookup"])
    s_z.to_csv(TAB / "s08_ambiguous_zone.csv")

    full = summarise(pd.read_csv(TAB / "s06_cv_folds.csv"), ["LogReg", "Tree", "RF", "Lookup"])
    paper = is_paper_output()
    figsize = paper_size("fig11_discount_dependence") if paper else (9, 3.4)
    layout = {"constrained_layout": True} if paper else {"layout": "tight"}
    fig, ax = plt.subplots(2, 1, figsize=figsize, sharex=False, **layout)
    w = 0.38
    names = ["LogReg", "Tree", "RF"]; x = np.arange(3)
    ax[0].bar(x - w / 2, [full.loc[n, "AUC_mean"] for n in names], w,
              label="With discount", color=C_PROFIT)
    ax[0].bar(x + w / 2, [s_nd.loc[n, "AUC_mean"] for n in names], w,
              label="No discount/Sales", color=C_LOSS, hatch="//" if paper else None)
    ax[0].set_xticks(x, names); ax[0].set(ylim=(0.5, 1.02), ylabel="ROC-AUC")
    panel_letter(ax[0], "a", paper=paper)
    if paper:
        ax[0].legend(fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.18),
                      ncol=2, borderaxespad=0)
    else:
        ax[0].legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    names2 = ["LogReg", "Tree", "RF", "Lookup"]; x2 = np.arange(4)
    ax[1].bar(x2, [s_z.loc[n, "AUC_mean"] for n in names2], color=[C_NEUTRAL, C_NEUTRAL, C_LOSS, C_ACCENT])
    for i, n in enumerate(names2):
        ax[1].text(i, s_z.loc[n, "AUC_mean"] + 0.01, f"{s_z.loc[n, 'AUC_mean']:.3f}",
                   ha="center", fontsize=6 if paper else 8)
    ax[1].set_xticks(x2, ["LogReg", "Tree", "RF", "Margin rule"])
    ax[1].set(ylabel="ROC-AUC")
    panel_letter(ax[1], "b", paper=paper)
    save(fig, "fig11_discount_dependence")
    story.add(8, "Mức phụ thuộc vào Discount và vùng chiết khấu mơ hồ",
        problem="Hiệu năng cao có phải chỉ nhờ Discount không? Ở vùng chiết khấu 0-20% (nơi lỗ không hiển nhiên), mô hình còn dự đoán tốt không?",
        approach=("(a) Bỏ Discount VÀ Sales (vì Sales cùng UnitListPrice, Quantity làm lộ lại Discount; kiểm tra: sai số khôi phục tối đa "
                  f"{recov:.1e}); (b) chỉ giữ các dòng có chiết khấu trong (0%, 20%]."),
        finding=(f"Bỏ Discount: AUC RF {s_nd.loc['RF','AUC_mean']:.3f}, LogReg {s_nd.loc['LogReg','AUC_mean']:.3f} "
                 f"(so với {full.loc['RF','AUC_mean']:.3f}/{full.loc['LogReg','AUC_mean']:.3f} khi có Discount). "
                 f"Vùng 0-20%: AUC RF {s_z.loc['RF','AUC_mean']:.3f}, LogReg {s_z.loc['LogReg','AUC_mean']:.3f}, Margin rule {s_z.loc['Lookup','AUC_mean']:.3f}."),
        new_problem="Luật tra biên dùng được vì mọi sản phẩm đã có lịch sử. Với sản phẩm MỚI (chưa có lịch sử) thì sao?",
        evidence=["figures/fig11_discount_dependence", "tables/s08_no_discount.csv", "tables/s08_ambiguous_zone.csv"])


if __name__ == "__main__":
    run()
