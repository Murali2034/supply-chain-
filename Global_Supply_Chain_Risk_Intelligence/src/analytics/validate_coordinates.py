
import pandas as pd

df = pd.read_csv("data/processed/dataco_cleaned.csv")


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

valid_coordinates = us_valid | pr_valid

invalid = df[~valid_coordinates].copy()

print("========== COORDINATE QUALITY REPORT ==========")

print("Total records:", len(df))
print("Valid according to broad bounds:", valid_coordinates.sum())
print("Potentially invalid records:", len(invalid))

print("\nInvalid records by country:")
print(invalid["Customer Country"].value_counts())

print("\nSample invalid records:")

print(
    invalid[
        [
            "Customer City",
            "Customer Country",
            "Latitude",
            "Longitude"
        ]
    ].head(20).to_string(index=False)
)


invalid.to_csv(
    "data/processed/invalid_coordinates.csv",
    index=False
)

print("\nInvalid coordinate records saved.")