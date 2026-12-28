
import pandas as pd
import matplotlib.pyplot as plt
import os


df = pd.read_csv("data/processed/dataco_cleaned.csv")


df["order date (DateOrders)"] = pd.to_datetime(
    df["order date (DateOrders)"],
    errors="coerce"
)


os.makedirs("reports/eda", exist_ok=True)

print("========== EDA REPORT ==========")


print("\nDataset Shape:", df.shape)

print("\nNumerical Summary:")
print(df.describe())


print("\nLate Delivery Distribution:")
print(df["Late_delivery_risk"].value_counts())


print("\nTop 10 Countries by Orders:")
print(
    df["Order Country"]
    .value_counts()
    .head(10)
)


print("\nShipping Mode Analysis:")
print(
    df.groupby("Shipping Mode")["Late_delivery_risk"]
    .agg(["count", "mean"])
    .sort_values("mean", ascending=False)
)


print("\nDelivery Status:")
print(df["Delivery Status"].value_counts())


df["Order_Month"] = (
    df["order date (DateOrders)"]
    .dt.to_period("M")
)

monthly_orders = df.groupby(
    "Order_Month"
).size()

print("\nMonthly Orders:")
print(monthly_orders)


print("\nTotal Sales:", df["Sales"].sum())

print(
    "Total Order Profit:",
    df["Order Profit Per Order"].sum()
)


print("\nGeographic Information:")

print("Unique Countries:", df["Customer Country"].nunique())

print("Unique Cities:", df["Customer City"].nunique())

print("Latitude Range:")
print(df["Latitude"].min(), df["Latitude"].max())

print("Longitude Range:")
print(df["Longitude"].min(), df["Longitude"].max())


risk_counts = df["Late_delivery_risk"].value_counts().sort_index()

plt.figure(figsize=(8, 5))
risk_counts.plot(kind="bar")

plt.title("Late Delivery Risk Distribution")
plt.xlabel("Late Delivery Risk")
plt.ylabel("Number of Records")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig("reports/eda/late_delivery_distribution.png")
plt.close()


shipping_risk = (
    df.groupby("Shipping Mode")["Late_delivery_risk"]
    .mean()
    .sort_values(ascending=False) * 100
)

plt.figure(figsize=(9, 5))
shipping_risk.plot(kind="bar")

plt.title("Late Delivery Risk by Shipping Mode")
plt.xlabel("Shipping Mode")
plt.ylabel("Late Delivery Risk (%)")
plt.xticks(rotation=20)
plt.tight_layout()

plt.savefig("reports/eda/shipping_mode_risk.png")
plt.close()


monthly_orders.index = monthly_orders.index.astype(str)

plt.figure(figsize=(12, 5))
monthly_orders.plot(kind="line", marker="o")

plt.title("Monthly Order Trends")
plt.xlabel("Month")
plt.ylabel("Number of Orders")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("reports/eda/monthly_orders.png")
plt.close()

print("\nEDA COMPLETED SUCCESSFULLY!")
print("Charts saved inside reports/eda/")
