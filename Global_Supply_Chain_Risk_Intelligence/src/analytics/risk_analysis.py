
import pandas as pd
import matplotlib.pyplot as plt
import os



DATA_PATH = "data/processed/dataco_cleaned.csv"
OUTPUT_DIR = "reports/risk_analysis"

df = pd.read_csv(DATA_PATH)

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("========== SUPPLY CHAIN RISK ANALYSIS ==========")
print("\nDataset Shape:", df.shape)



required_columns = [
    "Order Country",
    "Late_delivery_risk",
    "Shipping Mode",
    "order date (DateOrders)"
]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing required columns: {missing_columns}")

category_candidates = [
    "Category Name",
    "Product Category",
    "Product_Category"
]

category_column = next(
    (col for col in category_candidates if col in df.columns),
    None
)

if category_column is None:
    raise ValueError(
        "Product category column not found. "
        "Check the dataset column names."
    )


df["order date (DateOrders)"] = pd.to_datetime(
    df["order date (DateOrders)"],
    errors="coerce"
)



total_orders = len(df)
late_orders = int(df["Late_delivery_risk"].sum())
on_time_orders = total_orders - late_orders

overall_risk = (
    late_orders / total_orders * 100
    if total_orders > 0 else 0
)

print("\n========== OVERALL RISK SUMMARY ==========")

print("Total Orders:", total_orders)
print("Late Delivery Orders:", late_orders)
print("Non-Late Delivery Orders:", on_time_orders)
print(f"Overall Late Delivery Risk: {overall_risk:.2f}%")



country_risk = (
    df.groupby("Order Country")
    .agg(
        Total_Orders=("Late_delivery_risk", "count"),
        Late_Orders=("Late_delivery_risk", "sum"),
        Risk_Percentage=("Late_delivery_risk", "mean")
    )
    .reset_index()
)

country_risk["Risk_Percentage"] *= 100

country_risk["Risk_Level"] = pd.cut(
    country_risk["Risk_Percentage"],
    bins=[-1, 20, 60, 100],
    labels=["Low", "Medium", "High"]
)

country_risk = country_risk.sort_values(
    "Risk_Percentage",
    ascending=False
)

country_risk.to_csv(
    f"{OUTPUT_DIR}/country_wise_risk.csv",
    index=False
)

print("\n========== TOP 10 HIGH-RISK COUNTRIES ==========")
print(country_risk.head(10).to_string(index=False))

# High-risk countries with at least 100 orders
high_risk_countries = country_risk[
    (country_risk["Risk_Percentage"] > 60) &
    (country_risk["Total_Orders"] >= 100)
]

high_risk_countries.to_csv(
    f"{OUTPUT_DIR}/high_risk_countries.csv",
    index=False
)


category_risk = (
    df.groupby(category_column)
    .agg(
        Total_Orders=("Late_delivery_risk", "count"),
        Late_Orders=("Late_delivery_risk", "sum"),
        Risk_Percentage=("Late_delivery_risk", "mean")
    )
    .reset_index()
)

category_risk["Risk_Percentage"] *= 100

category_risk = category_risk.sort_values(
    "Risk_Percentage",
    ascending=False
)

category_risk.to_csv(
    f"{OUTPUT_DIR}/product_category_risk.csv",
    index=False
)

print("\n========== PRODUCT CATEGORY RISK ==========")
print(category_risk.to_string(index=False))


shipping_risk = (
    df.groupby("Shipping Mode")
    .agg(
        Total_Orders=("Late_delivery_risk", "count"),
        Late_Orders=("Late_delivery_risk", "sum"),
        Risk_Percentage=("Late_delivery_risk", "mean")
    )
    .reset_index()
)

shipping_risk["Risk_Percentage"] *= 100

shipping_risk = shipping_risk.sort_values(
    "Risk_Percentage",
    ascending=False
)

shipping_risk.to_csv(
    f"{OUTPUT_DIR}/shipping_mode_risk.csv",
    index=False
)

print("\n========== SHIPPING MODE RISK ==========")
print(shipping_risk.to_string(index=False))



df["Order_Month"] = (
    df["order date (DateOrders)"]
    .dt.to_period("M")
)

monthly_risk = (
    df.dropna(subset=["Order_Month"])
    .groupby("Order_Month")
    .agg(
        Total_Orders=("Late_delivery_risk", "count"),
        Late_Orders=("Late_delivery_risk", "sum"),
        Risk_Percentage=("Late_delivery_risk", "mean")
    )
    .reset_index()
)

monthly_risk["Order_Month"] = (
    monthly_risk["Order_Month"].astype(str)
)

monthly_risk["Risk_Percentage"] *= 100

monthly_risk.to_csv(
    f"{OUTPUT_DIR}/monthly_risk_trend.csv",
    index=False
)

print("\n========== MONTHLY RISK TREND ==========")
print(monthly_risk.to_string(index=False))



top_countries = country_risk.head(10).sort_values(
    "Risk_Percentage"
)

plt.figure(figsize=(11, 6))

plt.barh(
    top_countries["Order Country"],
    top_countries["Risk_Percentage"]
)

plt.title("Top 10 Countries by Late Delivery Risk")
plt.xlabel("Late Delivery Risk (%)")
plt.ylabel("Country")
plt.tight_layout()

plt.savefig(f"{OUTPUT_DIR}/country_wise_risk.png")
plt.close()



plt.figure(figsize=(11, 6))

plt.bar(
    category_risk[category_column].astype(str),
    category_risk["Risk_Percentage"]
)

plt.title("Late Delivery Risk by Product Category")
plt.xlabel("Product Category")
plt.ylabel("Late Delivery Risk (%)")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()

plt.savefig(f"{OUTPUT_DIR}/product_category_risk.png")
plt.close()



plt.figure(figsize=(9, 5))

plt.bar(
    shipping_risk["Shipping Mode"],
    shipping_risk["Risk_Percentage"]
)

plt.title("Late Delivery Risk by Shipping Mode")
plt.xlabel("Shipping Mode")
plt.ylabel("Late Delivery Risk (%)")
plt.xticks(rotation=20)
plt.tight_layout()

plt.savefig(f"{OUTPUT_DIR}/shipping_mode_risk.png")
plt.close()



plt.figure(figsize=(13, 5))

plt.plot(
    monthly_risk["Order_Month"],
    monthly_risk["Risk_Percentage"],
    marker="o"
)

plt.title("Monthly Late Delivery Risk Trend")
plt.xlabel("Month")
plt.ylabel("Late Delivery Risk (%)")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(f"{OUTPUT_DIR}/monthly_risk_trend.png")
plt.close()



print("\n========== RISK ANALYSIS COMPLETED ==========")

print("Overall Risk:", round(overall_risk, 2), "%")
print("High-Risk Countries:", len(high_risk_countries))

print("\nGenerated files:")
print("1. country_wise_risk.csv")
print("2. high_risk_countries.csv")
print("3. product_category_risk.csv")
print("4. shipping_mode_risk.csv")
print("5. monthly_risk_trend.csv")

print("\nCharts saved inside:", OUTPUT_DIR)
print("\nRISK ANALYSIS COMPLETED SUCCESSFULLY!")
