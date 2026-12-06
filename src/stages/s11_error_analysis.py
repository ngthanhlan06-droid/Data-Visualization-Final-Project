"""S11 - Phân tích lỗi."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import data_prep, story
from config import TAB, OOF, TARGET, C_LOSS, C_PROFIT, C_NEUTRAL
from viz_style import set_style, save


def run():
    set_style()
    df = data_prep.load_clean()
    d = df.assign(p=pd.read_csv(OOF)["p_RF"].values)
    d["pred"] = (d.p >= .5).astype(int)
    d["kind"] = np.select([(d.Loss == 1) & (d.pred == 1), (d.Loss == 1) & (d.pred == 0),
                           (d.Loss == 0) & (d.pred == 1)], ["TP", "FN", "FP"], "TN")
    d["gap"] = d.Discount - d.ListMargin           # >0: lỗ; gần 0: sát điểm hòa vốn
    d["wrong"] = d.kind.isin(["FN", "FP"])
    cnt = d.kind.value_counts()
    fn_sub = d[d.Loss == 1].groupby("Sub-Category").agg(loss_lines=("Loss", "size"), missed=("kind", lambda s: (s == "FN").sum()))
    fn_sub["miss_rate"] = fn_sub.missed / fn_sub.loss_lines
    fn_sub.sort_values("missed", ascending=False).to_csv(TAB / "s11_missed_by_subcategory.csv")
    d.groupby("kind").agg(lines=("Loss", "size"), mean_abs_gap=("gap", lambda s: s.abs().mean()),
                          mean_profit=("Profit", "mean"), total_profit=("Profit", "sum")).to_csv(TAB / "s11_error_summary.csv")
    med_err = d.loc[d.wrong, "gap"].abs().median(); med_ok = d.loc[~d.wrong, "gap"].abs().median()
    fn_usd = -d.loc[d.kind == "FN", "Profit"].sum(); loss_usd = -d.loc[d.Profit < 0, "Profit"].sum()

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    bins = np.linspace(-0.6, 0.6, 49)
    ax[0].hist(d.loc[~d.wrong, "gap"].clip(-.6, .6), bins=bins, color=C_NEUTRAL, alpha=.6, label="Correct")
    ax[0].hist(d.loc[d.wrong, "gap"].clip(-.6, .6), bins=bins, color=C_LOSS, alpha=.9, label="Wrong")
    ax[0].axvline(0, color="k", lw=1); ax[0].set_yscale("log"); ax[0].legend()
    ax[0].set(xlabel="Discount - list margin (0 = break-even)", ylabel="Order lines (log)", title="(a) Errors sit near break-even")
    t = fn_sub.sort_values("missed")
    ax[1].barh(t.index, t.missed, color=C_LOSS)
    ax[1].set(xlabel="Loss-making lines missed by RF", title="(b) Missed losses by sub-category")
    fig.tight_layout(); save(fig, "fig15_error_analysis")
    story.add(11, "Phân tích lỗi của Random Forest",
        problem="Mô hình sai ở những dòng nào, và sai lầm có đắt không?",
        approach="Từ dự đoán out-of-fold: phân loại TP/FP/FN/TN; đo khoảng cách tới điểm hòa vốn (Discount - ListMargin); thống kê dòng lỗ bị bỏ sót theo Sub-Category và theo USD.",
        finding=(f"Bỏ sót {int(cnt.get('FN',0))} dòng lỗ ({int(cnt.get('FN',0))/int(d.Loss.sum()):.0%} số dòng lỗ), gắn nhầm {int(cnt.get('FP',0))} dòng lãi. "
                 f"Khoảng cách trung vị tới hòa vốn: {med_err:.3f} ở dòng sai so với {med_ok:.3f} ở dòng đúng. "
                 f"Các dòng lỗ bị bỏ sót chiếm {fn_usd/loss_usd:.0%} tổng USD lỗ ({fn_usd:,.0f} USD)."),
        new_problem="Chọn ngưỡng cảnh báo thế nào để đáng tiền nhất, và so với một quy tắc đơn giản (trần chiết khấu 20%) thì sao?",
        evidence=["figures/fig15_error_analysis", "tables/s11_error_summary.csv", "tables/s11_missed_by_subcategory.csv"])


if __name__ == "__main__":
    run()
