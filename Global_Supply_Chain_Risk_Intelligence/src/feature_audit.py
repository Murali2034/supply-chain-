
import pandas as pd

DATA_PATH = "data/processed/dataco_cleaned.csv"

df = pd.read_csv(DATA_PATH)


selected_features = [
    "Type",
    "Category Name",
    "Customer Segment",
    "Market",
    "Order Region",
    "Order Country",
    "Shipping Mode",
    "Department Name",
    "Days for shipment (scheduled)",
    "Order Item Quantity",
    "Order Item Product Price",
    "Order Item Discount",
    "Order Item Discount Rate",
    "Order_Year",
    "Order_Month",
    "Order_Day",
    "Order_Weekday"
]


suspicious_columns = [
    "Days for shipping (real)",
    "Delivery Status",
    "Late_delivery_risk",
    "shipping date (DateOrders)",
    "actual shipping date",
    "Order Item Total",
    "Order Profit Per Order",
    "Order Item Profit Ratio",
    "Benefit per order",
    "Sales"
]

print("\n========== FEATURE AUDIT ==========")

print("\n1. SELECTED FEATURES")

for col in selected_features:
    if col in df.columns or col.startswith("Order_"):
        print("FOUND:", col)
    else:
        print("NOT FOUND:", col)

print("\n2. SUSPICIOUS / OUTCOME COLUMNS")

for col in suspicious_columns:
    if col in df.columns:
        print("REVIEW:", col)

print("\n3. TARGET COLUMN")

print("Late_delivery_risk:", "Late_delivery_risk" in df.columns)

print("\n4. COMPLETE DATASET COLUMNS")

for i, col in enumerate(df.columns, start=1):
    print(f"{i}. {col}")

print("\n========== AUDIT COMPLETED ==========")
