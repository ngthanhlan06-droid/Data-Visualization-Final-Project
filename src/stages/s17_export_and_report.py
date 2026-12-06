"""S17 - Xuất dữ liệu cho Power BI và tự sinh tài liệu chuỗi vấn đề."""
import pandas as pd
import data_prep, story
from config import PBI, TARGET, OOF
from viz_style import is_paper_output, write_paper_figure_report


def run():
    PBI.mkdir(parents=True, exist_ok=True)
    f = data_prep.load_clean()
    pred = pd.read_csv(OOF)[["Row ID", "p_RF"]].rename(columns={"p_RF": "p_loss_rf"})
    f = f.merge(pred, on="Row ID", how="left")
    fact = f[["Row ID", "Order ID", "Order Date", "Ship Date", "Customer ID", "Product ID", "Postal Code", "Ship Mode",
              "Sales", "Quantity", "Discount", "Profit", TARGET, "ListMargin", "p_loss_rf", "DiscountBand", "ShipDays"]]
    dims = {
        "dim_product": f[["Product ID", "Category", "Sub-Category", "Product Name"]].drop_duplicates("Product ID"),
        "dim_customer": f[["Customer ID", "Customer Name", "Segment"]].drop_duplicates("Customer ID"),
        "dim_geo": f[["Postal Code", "City", "State", "Region", "Country"]].drop_duplicates("Postal Code")}
    dates = pd.date_range(f["Order Date"].min().replace(month=1, day=1), f["Order Date"].max().replace(month=12, day=31))
    dims["dim_date"] = pd.DataFrame({"Date": dates, "Year": dates.year, "Quarter": dates.quarter,
                                     "Month": dates.month, "MonthName": dates.strftime("%b")})
    fact.to_csv(PBI / "fact_sales.csv", index=False)
    for k, v in dims.items():
        v.to_csv(PBI / f"{k}.csv", index=False)
    story.write_markdown()
    if is_paper_output():
        write_paper_figure_report()
    print("Power BI tables -> powerbi/ ; story -> docs/PROBLEM_FLOW.md")


if __name__ == "__main__":
    run()
