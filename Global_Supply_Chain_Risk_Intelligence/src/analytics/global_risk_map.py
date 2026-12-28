
import pandas as pd
import plotly.express as px
import pycountry
import re
import unicodedata

from babel import Locale
from pathlib import Path




BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "dataco_cleaned.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "reports"
    / "geography"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)




def normalize_country(name):

    name = str(name).strip().lower()

    name = unicodedata.normalize("NFKD", name)

    name = "".join(
        char for char in name
        if not unicodedata.combining(char)
    )

    name = re.sub(r"[^a-z0-9]", "", name)

    return name




country_mapping = {}

for language in ["en", "es"]:

    locale = Locale.parse(language)

    for alpha2, country_name in locale.territories.items():

        if len(alpha2) != 2:
            continue

        country = pycountry.countries.get(
            alpha_2=alpha2
        )

        if country:

            country_mapping[
                normalize_country(country_name)
            ] = country.alpha_3




for country in pycountry.countries:

    country_mapping[
        normalize_country(country.name)
    ] = country.alpha_3

    if hasattr(country, "official_name"):

        country_mapping[
            normalize_country(country.official_name)
        ] = country.alpha_3

    if hasattr(country, "common_name"):

        country_mapping[
            normalize_country(country.common_name)
        ] = country.alpha_3




aliases = {

    "eeuu": "USA",
    "estadosunidos": "USA",
    "estadosunidosdeamerica": "USA",
    "unitedstatesofamerica": "USA",

    "uk": "GBR",
    "unitedkingdom": "GBR",

    "russia": "RUS",
    "southkorea": "KOR",
    "northkorea": "PRK",

    "vietnam": "VNM",
    "iran": "IRN",
    "bolivia": "BOL",
    "venezuela": "VEN",
    "tanzania": "TZA",
    "syria": "SYR",
    "moldova": "MDA",
    "laos": "LAO",
    "brunei": "BRN",
    "taiwan": "TWN"

}

country_mapping.update(aliases)




print("\n========== LOADING DATASET ==========")

if not DATA_PATH.exists():

    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )

df = pd.read_csv(
    DATA_PATH,
    encoding="latin1",
    low_memory=False
)

print("Original records:", len(df))




required_columns = [
    "Order Id",
    "Order Country",
    "Late_delivery_risk"
]

for column in required_columns:

    if column not in df.columns:

        raise ValueError(
            f"Required column missing: {column}"
        )




print("\n========== PREPARING ORDERS ==========")

df["Late_delivery_risk"] = pd.to_numeric(
    df["Late_delivery_risk"],
    errors="coerce"
)

df = df.dropna(
    subset=[
        "Order Id",
        "Order Country",
        "Late_delivery_risk"
    ]
)



orders = df.drop_duplicates(
    subset=["Order Id"]
).copy()

# Convert target to integer

orders["Late_delivery_risk"] = (
    orders["Late_delivery_risk"].astype(int)
)

print("Unique orders:", len(orders))




print("\n========== COUNTRY MAPPING ==========")

orders["ISO3"] = (
    orders["Order Country"]
    .astype(str)
    .apply(
        lambda country: country_mapping.get(
            normalize_country(country)
        )
    )
)



unmapped = sorted(
    orders.loc[
        orders["ISO3"].isna(),
        "Order Country"
    ].unique()
)

print("Unmapped countries:", unmapped)


mapped_orders = orders.dropna(
    subset=["ISO3"]
).copy()




print("\n========== COUNTRY RISK ANALYSIS ==========")

country_risk = (
    mapped_orders
    .groupby("ISO3")
    .agg(

        Country=("Order Country", "first"),

        Total_Orders=("Order Id", "nunique"),

        Late_Risk_Count=(
            "Late_delivery_risk",
            "sum"
        ),

        Late_Risk_Percentage=(
            "Late_delivery_risk",
            "mean"
        )

    )
    .reset_index()
)



country_risk["Late_Risk_Percentage"] = (
    country_risk["Late_Risk_Percentage"] * 100
)




def classify_risk(value):

    if value < 20:

        return "Low Risk"

    elif value <= 60:

        return "Medium Risk"

    else:

        return "High Risk"


country_risk["Risk_Level"] = (
    country_risk["Late_Risk_Percentage"]
    .apply(classify_risk)
)




color_map = {

    "Low Risk": "#00E676",

    "Medium Risk": "#FFD600",

    "High Risk": "#FF1744"

}



print("\n========== CREATING GLOBAL MAP ==========")


fig = px.scatter_geo(
    country_risk,
    locations="ISO3",
    locationmode="ISO-3",

    color="Risk_Level",
    color_discrete_map={
        "Low Risk": "#00FF66",
        "Medium Risk": "#FFD600",
        "High Risk": "#FF1744"
    },

    hover_name="Country",

    hover_data={
        "ISO3": False,
        "Total_Orders": True,
        "Late_Risk_Count": True,
        "Late_Risk_Percentage": ":.2f",
        "Risk_Level": True
    },

    category_orders={
        "Risk_Level": [
            "Low Risk",
            "Medium Risk",
            "High Risk"
        ]
    },

    projection="natural earth"
)



fig.update_traces(
    marker=dict(
        size=12,
        opacity=1,
        symbol="circle",
        line=dict(
            width=1.5,
            color="white"
        )
    )
)




fig.update_geos(

    scope="world",

    projection_type="natural earth",

    showland=True,

    landcolor="#477DBB",

    showocean=True,

    oceancolor="#071426",

    showcountries=True,

    countrycolor="#193B61",

    showcoastlines=True,

    coastlinecolor="#193B61",

    showframe=False,

    bgcolor="#071426"

)




fig.update_layout(

    autosize=True,

    height=750,

    paper_bgcolor="#071426",

    plot_bgcolor="#071426",

    font=dict(

        family="Arial",

        color="white",

        size=13

    ),

    title=dict(

        text=(
            "GLOBAL SUPPLY CHAIN "
            "RISK INTELLIGENCE"
        ),

        x=0.5,

        y=0.96,

        font=dict(

            size=24,

            color="white"

        )

    ),

    legend=dict(

        title=dict(

            text="RISK LEVEL",

            font=dict(

                color="white",

                size=15

            )

        ),

        orientation="v",

        x=1.02,

        y=0.75,

        font=dict(

            color="white",

            size=14

        ),

        bgcolor="#10233D",

        bordercolor="#294968",

        borderwidth=1

    ),

    margin=dict(

        l=10,

        r=120,

        t=90,

        b=20

    )

)


# ==================================================
# 13. SAVE INTERACTIVE MAP
# ==================================================

output_file = (
    OUTPUT_DIR
    / "global_order_risk_map.html"
)

fig.write_html(

    output_file,

    config={

        "scrollZoom": True,

        "displayModeBar": True,

        "responsive": True

    }

)


# ==================================================
# 14. FINAL SUMMARY
# ==================================================

print("\n========== GLOBAL RISK MAP SUMMARY ==========")

print(
    "Original dataset records:",
    len(df)
)

print(
    "Unique orders:",
    len(orders)
)

print(
    "Mapped orders:",
    len(mapped_orders)
)

print(
    "Countries mapped:",
    country_risk["ISO3"].nunique()
)

print("\nRisk classification:")

print(
    country_risk["Risk_Level"].value_counts()
)

print("\nCountry-wise risk:")

print(

    country_risk[
        [
            "Country",
            "Total_Orders",
            "Late_Risk_Percentage",
            "Risk_Level"
        ]
    ].to_string(index=False)

)

print("\nInteractive map saved:")

print(output_file)


# ==================================================
# 15. DISPLAY MAP
# ==================================================

fig.show(

    config={

        "scrollZoom": True,

        "displayModeBar": True,

        "responsive": True

    }

)
