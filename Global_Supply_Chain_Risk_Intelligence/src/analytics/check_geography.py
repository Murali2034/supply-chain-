
import pandas as pd

df = pd.read_csv("data/processed/dataco_cleaned.csv")

print("========== GEOGRAPHIC VALIDATION ==========")


print("\nCustomer Countries:")
print(df["Customer Country"].value_counts())


print("\nTotal Order Countries:")
print(df["Order Country"].nunique())

print("\nTop 20 Order Countries:")
print(df["Order Country"].value_counts().head(20))


print("\nCustomer Country and Order Country combinations:")
print(
    df.groupby(
        ["Customer Country", "Order Country"]
    ).size().head(20)
)


print("\nCoordinates by Customer Country:")
print(
    df.groupby("Customer Country")
    .agg(
        latitude_min=("Latitude", "min"),
        latitude_max=("Latitude", "max"),
        longitude_min=("Longitude", "min"),
        longitude_max=("Longitude", "max"),
        unique_cities=("Customer City", "nunique")
    )
)


print("\nSample Geographic Records:")
print(
    df[
        [
            "Customer City",
            "Customer Country",
            "Order City",
            "Order Country",
            "Latitude",
            "Longitude"
        ]
    ].head(20).to_string(index=False)
)


print(
    "\nUnique coordinate pairs:",
    df[["Latitude", "Longitude"]].drop_duplicates().shape[0]
)
