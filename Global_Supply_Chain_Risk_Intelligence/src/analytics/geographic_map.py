
import pandas as pd
import plotly.express as px
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data" / "processed" / "map_data.csv"
OUTPUT_DIR = BASE_DIR / "reports" / "geography"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)

print("========== GEOGRAPHIC MAP ==========")
print("Total locations:", len(df))


fig = px.scatter_geo(
    df,
    lat="Latitude",
    lon="Longitude",
    color="Late_Risk_Percentage",
    size="Total_Orders",
    hover_name="Customer City",
    hover_data={
        "Customer Country": True,
        "Total_Orders": True,
        "Late_Risk_Count": True,
        "Late_Risk_Percentage": ":.2f",
        "Average_Sales": ":.2f",
        "Latitude": False,
        "Longitude": False
    },
    color_continuous_scale="RdYlGn_r",
    projection="natural earth",
    title="Global Customer Location & Late Delivery Risk"
)

fig.update_layout(
    geo=dict(
        showland=True,
        showcountries=True,
        showocean=True,
        landcolor="rgb(240, 240, 240)"
    ),
    height=700
)


output_file = OUTPUT_DIR / "customer_risk_map.html"

fig.write_html(output_file)

print("Map saved:", output_file)

fig.show()