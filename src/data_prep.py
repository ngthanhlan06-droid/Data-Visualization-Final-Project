"""Đọc, làm sạch, tạo nhãn và đặc trưng."""
import pandas as pd
from config import RAW, CLEAN, TARGET


def load_raw() -> pd.DataFrame:
    return pd.read_csv(RAW, encoding="latin1")


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Ngày theo định dạng tháng/ngày/năm (11/8/2016 = 8-Nov-2016)
    df["Order Date"] = pd.to_datetime(df["Order Date"], format="%m/%d/%Y")
    df["Ship Date"] = pd.to_datetime(df["Ship Date"], format="%m/%d/%Y")
    df["Postal Code"] = df["Postal Code"].astype(str).str.zfill(5)
    df[TARGET] = (df["Profit"] < 0).astype(int)
    df["ShipDays"] = (df["Ship Date"] - df["Order Date"]).dt.days
    df["OrderMonth"] = df["Order Date"].dt.month
    df["OrderYear"] = df["Order Date"].dt.year
    df["ListSales"] = df["Sales"] / (1 - df["Discount"])          # doanh số nếu không chiết khấu
    df["UnitListPrice"] = df["ListSales"] / df["Quantity"]
    # Biên lợi nhuận tại giá niêm yết: dòng lỗ  <=>  Discount > ListMargin
    df["ListMargin"] = ((df["ListSales"] - (df["Sales"] - df["Profit"])) / df["ListSales"]).round(3)
    df["ProfitMargin"] = df["Profit"] / df["Sales"]
    df["DiscountBand"] = pd.cut(df["Discount"], [-0.001, 0, 0.1, 0.2, 0.3, 0.5, 1.0],
                                labels=["0%", "0-10%", "10-20%", "20-30%", "30-50%", ">50%"])
    return df


def load_clean() -> pd.DataFrame:
    df = pd.read_csv(CLEAN, parse_dates=["Order Date", "Ship Date"])
    df["DiscountBand"] = pd.Categorical(df["DiscountBand"],
        ["0%", "0-10%", "10-20%", "20-30%", "30-50%", ">50%"], ordered=True)
    return df


def build():
    df = clean(load_raw())
    CLEAN.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN, index=False)
    return df
