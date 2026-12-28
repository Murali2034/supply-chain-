
import pandas as pd
import matplotlib.pyplot as plt
import os


df = pd.read_csv("data/processed/dataco_cleaned.csv")

OUTPUT_DIR = "reports/risk_validation"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("========== COUNTRY RISK VALIDATION ==========")



required = ["Order Country", "Late_delivery_risk"]

missing = [col for col in required if col not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

df = df.dropna(subset=required).copy()



country_stats = (
    df.groupby("Order Country")
    .agg(
        Total_Orders=("Late_delivery_risk", "count"),
        Late_Orders=("Late_delivery_risk", "sum")
    )
    .reset_index()
)

country_stats["Risk_Percentage"] = (
    country_stats["Late_Orders"] /
    country_stats["Total_Orders"] * 100
)



MIN_ORDERS = 100

validated = country_stats[
    country_stats["Total_Orders"] >= MIN_ORDERS
].copy()

validated["Risk_Level"] = pd.cut(
    validated["Risk_Percentage"],
    bins=[-0.001, 20, 60, 100],
    labels=["Low", "Medium", "High"]
)

validated = validated.sort_values(
    "Risk_Percentage",
    ascending=False
)



validated.to_csv(
    f"{OUTPUT_DIR}/validated_country_risk.csv",
    index=False
)


excluded = country_stats[
    country_stats["Total_Orders"] < MIN_ORDERS
].copy()

excluded.to_csv(
    f"{OUTPUT_DIR}/low_volume_countries.csv",
    index=False
)



print("\nTotal Countries:", len(country_stats))
print("Validated Countries:", len(validated))
print("Excluded Low-Volume Countries:", len(excluded))

print("\nRisk Level Distribution:")
print(validated["Risk_Level"].value_counts())

print("\nTOP 10 VALIDATED HIGH-RISK COUNTRIES:")
print(validated.head(10).to_string(index=False))



top_10 = validated.head(10).sort_values(
    "Risk_Percentage"
)

plt.figure(figsize=(11, 6))

plt.barh(
    top_10["Order Country"],
    top_10["Risk_Percentage"]
)

plt.title("Top 10 Validated Countries by Late Delivery Risk")
plt.xlabel("Late Delivery Risk (%)")
plt.ylabel("Country")
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/validated_country_risk.png",
    dpi=300
)

plt.close()



plt.figure(figsize=(10, 6))

plt.scatter(
    validated["Total_Orders"],
    validated["Risk_Percentage"],
    alpha=0.7
)

plt.title("Country Order Volume vs Late Delivery Risk")
plt.xlabel("Total Orders")
plt.ylabel("Late Delivery Risk (%)")
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/country_volume_vs_risk.png",
    dpi=300
)

plt.close()



print("\nGenerated Files:")
print("1. validated_country_risk.csv")
print("2. low_volume_countries.csv")
print("3. validated_country_risk.png")
print("4. country_volume_vs_risk.png")

print("\nCOUNTRY RISK VALIDATION COMPLETED!")
