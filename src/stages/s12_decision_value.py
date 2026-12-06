"""S12 - Giá trị quyết định: chọn ngưỡng và so với quy tắc trần chiết khấu."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import data_prep, story
from config import TAB, OOF, C_LOSS, C_PROFIT, C_NEUTRAL, C_ACCENT
from viz_style import set_style, save


def evaluate(flag, d, loss_usd, gain_usd):
    return dict(flagged_pct=flag.mean(), loss_captured=(-d.Profit[flag & (d.Profit < 0)].sum()) / loss_usd,
                profit_forgone=d.Profit[flag & (d.Profit > 0)].sum() / gain_usd, net_usd=-d.Profit[flag].sum())


def run():
    set_style()
    df = data_prep.load_clean()
    o = pd.read_csv(OOF)
    d = df.assign(p=o["p_RF"].values, pl=o["p_Lookup"].values)
    loss_usd = -d.Profit[d.Profit < 0].sum(); gain_usd = d.Profit[d.Profit > 0].sum()
    rows = [dict(threshold=t, **evaluate(d.p >= t, d, loss_usd, gain_usd)) for t in np.round(np.arange(.05, .96, .05), 2)]
    tab = pd.DataFrame(rows); tab.to_csv(TAB / "s12_threshold_value.csv", index=False)
    best = tab.loc[tab.net_usd.idxmax()]
    rule = evaluate(d.Discount > 0.2, d, loss_usd, gain_usd)
    pd.DataFrame([rule]).to_csv(TAB / "s12_rule_discount_cap_20.csv", index=False)
    at50 = tab[tab.threshold == 0.5].iloc[0]
    ml_ = evaluate(d.pl >= 0.5, d, loss_usd, gain_usd)

    def gain_curve(p):
        s = d.assign(p_=p).sort_values("p_", ascending=False)
        x = np.arange(1, len(s) + 1) / len(s)
        y = (-s.Profit.where(s.Profit < 0, 0)).cumsum() / loss_usd
        return x, y.values
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.7))
    for name, p, c in [("RF", d.p.values, C_LOSS), ("Margin rule", d.pl.values, C_ACCENT)]:
        x, y = gain_curve(p); ax[0].plot(x * 100, y * 100, color=c, label=name)
    ax[0].plot([0, 100], [0, 100], "k:", lw=1, label="Random")
    ax[0].scatter([rule["flagged_pct"] * 100], [rule["loss_captured"] * 100], color=C_NEUTRAL, zorder=3, label="Cap discount at 20%")
    ax[0].set(xlabel="Share of order lines flagged (%)", ylabel="Share of gross loss (USD) captured (%)",
              title="(a) Cumulative gain"); ax[0].legend(fontsize=8, loc="lower right")
    ax[1].plot(tab.threshold, tab.net_usd / 1000, color=C_LOSS, marker="o", ms=3)
    ax[1].axhline(rule["net_usd"] / 1000, color=C_NEUTRAL, ls="--", label="Cap discount at 20%")
    ax[1].scatter([best.threshold], [best.net_usd / 1000], color="k", zorder=3, label=f"Best threshold {best.threshold:.2f}")
    ax[1].set(xlabel="RF risk threshold", ylabel="Net value of not selling flagged lines (USD thousand)",
              title="(b) Net value by threshold"); ax[1].legend(fontsize=8)
    fig.tight_layout(); save(fig, "fig16_decision_value")
    story.add(12, "Giá trị quyết định: chọn ngưỡng cảnh báo",
        problem="Dùng điểm rủi ro để sàng lọc (không bán / giảm chiết khấu) thì lợi bao nhiêu, và hơn quy tắc trần chiết khấu 20% không?",
        approach=("Giả định đơn giản, nêu rõ: dòng bị gắn cờ sẽ không được bán ở mức chiết khấu đó, bỏ qua ảnh hưởng lên nhu cầu. "
                  "Giá trị ròng = -tổng Profit của các dòng bị gắn cờ. So RF theo ngưỡng với quy tắc 'Discount > 20%' (biểu đồ lợi tích lũy theo Provost & Fawcett, ch.8)."),
        finding=(f"Ngưỡng 0,5: gắn cờ {at50.flagged_pct:.1%} dòng, bắt {at50.loss_captured:.0%} USD lỗ, bỏ lỡ {at50.profit_forgone:.1%} USD lãi, giá trị ròng {at50.net_usd:,.0f} USD. "
                 f"Ngưỡng tốt nhất {best.threshold:.2f}: ròng {best.net_usd:,.0f} USD. "
                 f"Quy tắc trần 20%: gắn cờ {rule['flagged_pct']:.1%}, bắt {rule['loss_captured']:.0%} USD lỗ, bỏ lỡ {rule['profit_forgone']:.1%} USD lãi, ròng {rule['net_usd']:,.0f} USD. "
                 f"Margin rule (ngưỡng 0,5): gắn cờ {ml_['flagged_pct']:.1%}, bắt {ml_['loss_captured']:.0%}, bỏ lỡ {ml_['profit_forgone']:.1%}, ròng {ml_['net_usd']:,.0f} USD."),
        new_problem="Kết quả có bền theo thời gian không? Mô hình huấn luyện trên quá khứ có dự đoán đúng năm sau không?",
        evidence=["figures/fig16_decision_value", "tables/s12_threshold_value.csv", "tables/s12_rule_discount_cap_20.csv"])


if __name__ == "__main__":
    run()
