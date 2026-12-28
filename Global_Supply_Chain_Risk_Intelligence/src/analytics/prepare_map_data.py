
import pandas as pd
import os

INPUT_PATH = "data/processed/dataco_cleaned.csv"
OUTPUT_PATH = "data/processed/map_data.csv"

df = pd.read_csv(INPUT_PATH)


us_valid = (
    (df["Customer Country"] == "EE. UU.")
    & df["Latitude"].between(17, 72)
    & df["Longitude"].between(-180, -60)
)

pr_valid = (
    (df["Customer Country"] == "Puerto Rico")
    & df["Latitude"].between(17, 19.5)
    & df["Longitude"].between(-68.5, -65)
)

valid = us_valid | pr_valid


map_df = df.loc[valid].copy()


location_summary = (
    map_df.groupby(
        [
            "Customer City",
            "Customer Country",
            "Latitude",
            "Longitude"
        ],
        as_index=False
    )
    .agg(
        Total_Orders=("Order Id", "count"),
        Late_Risk_Count=("Late_delivery_risk", "sum"),
        Average_Sales=("Sales", "mean")
    )
)

location_summary["Late_Risk_Percentage"] = (
    location_summary["Late_Risk_Count"]
    / location_summary["Total_Orders"] * 100
)

os.makedirs("data/processed", exist_ok=True)

location_summary.to_csv(OUTPUT_PATH, index=False)

print("========== MAP DATA PREPARATION ==========")
print("Original records:", len(df))
print("Valid coordinate records:", len(map_df))
print("Invalid coordinate records excluded:", len(df) - len(map_df))
print("Unique mapped locations:", len(location_summary))
print("Output:", OUTPUT_PATH)
print("\nSample:")
print(location_summary.head(10))
