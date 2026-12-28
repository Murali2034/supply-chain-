
import pandas as pd
import os


INPUT_PATH = "data/raw/DataCoSupplyChainDataset.csv"
OUTPUT_PATH = "data/processed/dataco_cleaned.csv"


os.makedirs("data/processed", exist_ok=True)


df = pd.read_csv(
    INPUT_PATH,
    encoding="latin1",
    low_memory=False
)

print("Original Shape:", df.shape)


df.columns = df.columns.str.strip()


empty_columns = df.columns[df.isnull().all()].tolist()
df.drop(columns=empty_columns, inplace=True)

print("\nCompletely empty columns:", empty_columns)


high_missing_columns = [
    "Order Zipcode"
]

df.drop(
    columns=high_missing_columns,
    errors="ignore",
    inplace=True
)


personal_columns = [
    "Customer Email",
    "Customer Fname",
    "Customer Lname",
    "Customer Password",
    "Customer Street",
    "Customer Zipcode"
]

df.drop(
    columns=personal_columns,
    errors="ignore",
    inplace=True
)


unnecessary_columns = [
    "Product Image"
]

df.drop(
    columns=unnecessary_columns,
    errors="ignore",
    inplace=True
)


date_columns = [
    "order date (DateOrders)",
    "shipping date (DateOrders)"
]

for col in date_columns:
    if col in df.columns:
        df[col] = pd.to_datetime(
            df[col],
            errors="coerce"
        )


df.drop_duplicates(inplace=True)


if "Latitude" in df.columns and "Longitude" in df.columns:
    invalid_coordinates = (
        ~df["Latitude"].between(-90, 90)
        | ~df["Longitude"].between(-180, 180)
    )

    print(
        "\nInvalid coordinate records:",
        invalid_coordinates.sum()
    )


df.to_csv(OUTPUT_PATH, index=False)


print("\n========== CLEANING COMPLETED ==========")

print("Final Shape:", df.shape)

print("\nRemaining Missing Values:")
print(df.isnull().sum()[df.isnull().sum() > 0])

print("\nTarget Distribution:")
print(df["Late_delivery_risk"].value_counts())

print("\nCleaned file saved at:", OUTPUT_PATH)
