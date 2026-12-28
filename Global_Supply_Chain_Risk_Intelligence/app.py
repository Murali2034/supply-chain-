
import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import os
import sys
from pathlib import Path
from datetime import date
from src.database import save_prediction




st.set_page_config(
    page_title="Global Supply Chain Risk Intelligence",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "processed" / "dataco_cleaned.csv"

MODEL_PATH = (
    BASE_DIR / "models" / "xgboost_supply_chain_model_v2.joblib"
)

MAP_PATH = (
    BASE_DIR / "reports" / "geography" /
    "global_order_risk_map.html"
)

REPORT_DIR = BASE_DIR / "reports" / "risk_analysis"

MODEL_REPORT_DIR = BASE_DIR / "reports" / "model"




st.markdown("""
<style>

.stApp {
    background-color: #0B1220;
    color: #F1F5F9;
}

[data-testid="stSidebar"] {
    background-color: #111D32;
    border-right: 1px solid #243B5A;
}

[data-testid="stSidebar"] * {
    color: #E2E8F0;
}

.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #FFFFFF;
    margin-bottom: 5px;
}

.subtitle {
    color: #94A3B8;
    font-size: 15px;
    margin-bottom: 25px;
}

.section-title {
    color: #FFFFFF;
    font-size: 25px;
    font-weight: 750;
    margin-bottom: 5px;
}

.section-subtitle {
    color: #94A3B8;
    font-size: 14px;
    margin-bottom: 20px;
}

.metric-card {
    background: linear-gradient(135deg, #172A46, #1C3557);
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #29476C;
    min-height: 125px;
}

.metric-label {
    color: #A9BCD4;
    font-size: 13px;
    font-weight: 600;
}

.metric-value {
    color: #FFFFFF;
    font-size: 28px;
    font-weight: 800;
    margin-top: 10px;
}

.metric-icon {
    font-size: 22px;
}

.info-card {
    background-color: #172A46;
    border: 1px solid #29476C;
    border-radius: 14px;
    padding: 22px;
    margin-bottom: 15px;
}

.info-card h3 {
    color: #FFFFFF;
}

.info-card p {
    color: #A9BCD4;
}

div.stButton > button {
    background: linear-gradient(90deg, #2459D3, #287BCB);
    color: white;
    border: none;
    border-radius: 9px;
    padding: 10px 22px;
    font-weight: 700;
    transition: 0.2s;
}

div.stButton > button:hover {
    background: linear-gradient(90deg, #3477F2, #36A0E0);
    border: none;
    transform: translateY(-2px);
}

.stTextInput input,
.stNumberInput input,
.stDateInput input,
.stSelectbox div[data-baseweb="select"] {
    background-color: #172A46;
    color: white;
    border-radius: 8px;
}


/* Make all Streamlit form labels clearly visible */

div[data-testid="stWidgetLabel"],
div[data-testid="stWidgetLabel"] *,
.stSelectbox label,
.stNumberInput label,
.stTextInput label,
.stDateInput label {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    opacity: 1 !important;
    font-size: 16px !important;
    font-weight: 600 !important;
}
div[data-testid="stMetric"] {
    background-color: #172A46;
    border: 1px solid #29476C;
    padding: 15px;
    border-radius: 12px;
}

div[data-testid="stMetricLabel"] {
    color: #A9BCD4;
}

div[data-testid="stMetricValue"] {
    color: #FFFFFF;
}

hr {
    border-color: #29476C;
}

</style>
""", unsafe_allow_html=True)



@st.cache_data
def load_dataset():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH, low_memory=False)

    if "order date (DateOrders)" in df.columns:
        df["order date (DateOrders)"] = pd.to_datetime(
            df["order date (DateOrders)"],
            errors="coerce"
        )

    return df


@st.cache_resource
def load_model_artifact():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)



def import_explanation_module():

    src_path = str(BASE_DIR / "src")

    if src_path not in sys.path:
        sys.path.insert(0, src_path)

    try:
        from shap_explainability import explain_order
        return explain_order

    except Exception as error:
        raise ImportError(
            f"Could not load src/shap_explainability.py: {error}"
        )




def format_number(value):

    return f"{value:,.0f}"


def format_currency(value):

    return f"${value:,.2f}"


def metric_card(icon, label, value):

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-icon">{icon}</div>
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def section_heading(title, subtitle):

    st.markdown(
        f"""
        <div class="section-title">{title}</div>
        <div class="section-subtitle">{subtitle}</div>
        """,
        unsafe_allow_html=True
    )


def get_options(df, column):

    if column not in df.columns:
        return ["Unknown"]

    values = (
        df[column]
        .dropna()
        .astype(str)
        .str.strip()
    )

    values = sorted(
        value for value in values.unique()
        if value and value.lower() not in ["nan", "none"]
    )

    return values if values else ["Unknown"]


def find_column(df, possible_names):

    lower_columns = {
        str(column).strip().lower(): column
        for column in df.columns
    }

    for name in possible_names:

        if name.lower() in lower_columns:
            return lower_columns[name.lower()]

    return None


def read_report(filename):

    path = REPORT_DIR / filename

    if path.exists():
        return pd.read_csv(path)

    return None


def dark_chart(fig, height=400):

    fig.update_layout(
        height=height,
        paper_bgcolor="#111D32",
        plot_bgcolor="#172A46",

        font=dict(
            color="#FFFFFF",
            size=14
        ),

        title=dict(
            font=dict(
                color="#FFFFFF",
                size=20
            )
        ),

        legend=dict(
            font=dict(
                color="#FFFFFF",
                size=13
            )
        ),

        margin=dict(
            l=20,
            r=20,
            t=60,
            b=35
        )
    )

    fig.update_xaxes(
        color="#FFFFFF",
        title_font=dict(color="#FFFFFF"),
        tickfont=dict(color="#FFFFFF"),
        gridcolor="#29476C",
        zerolinecolor="#FFFFFF"
    )

    fig.update_yaxes(
        color="#FFFFFF",
        title_font=dict(color="#FFFFFF"),
        tickfont=dict(color="#FFFFFF"),
        gridcolor="#29476C",
        zerolinecolor="#FFFFFF"
    )

   
    fig.update_traces(
        selector=dict(type="bar"),
        textfont=dict(color="#FFFFFF")
    )

    fig.update_annotations(
        font=dict(color="#FFFFFF")
    )

    return fig





try:

    df = load_dataset()
    artifact = load_model_artifact()

except Exception as error:

    st.error(f"Application initialization failed: {error}")

    st.info(
        "Please verify the dataset and model paths in the project."
    )

    st.stop()




with st.sidebar:

    st.markdown(
        """
        <h2 style="color:#FFFFFF;">
        🌐 Real Time Supply chain
        </h2>
        <p style="color:#94A3B8;">
        Risk Intelligence Platform
        </p>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Home",
            "Executive Dashboard",
            "Global Risk Map",
            "Historical Analytics",
            "Order Risk Prediction",
            "Order Explanation",
            "Data & Model Insights"
        ],
        label_visibility="visible"
    )

    st.divider()

    st.markdown(
        """
        <p style="color:#94A3B8;font-size:12px;">
        MODEL VERSION<br>
        XGBoost V2
        </p>
        <p style="color:#94A3B8;font-size:12px;">
        DATA SOURCE<br>
        DataCo Supply Chain Dataset
        </p>
        """,
        unsafe_allow_html=True
    )




if page == "Home":

    components.html(
        """
        <div style="
            text-align:center;
            padding:85px 15px 35px 15px;
            background-color:transparent;
        ">
            <div style="font-size:65px;margin-bottom:15px;">
                🌐
            </div>

            <h1 style="color:white;font-size:42px;font-weight:850;">
                GLOBAL SUPPLY CHAIN
            </h1>

            <h1 style="color:#64A5FF;font-size:42px;font-weight:850;">
                RISK INTELLIGENCE
            </h1>

            <p style="
                color:#A9BCD4;
                font-size:17px;
                max-width:750px;
                margin:auto;
            ">
                An AI-powered platform for analyzing historical
                supply chain delivery risks, understanding global
                risk patterns, and predicting individual order risks.
            </p>
        </div>
        """,
        height=350,
        scrolling=False
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        metric_card(
            "📦",
            "Historical Records",
            format_number(len(df))
        )

    with col2:
        countries = (
            df["Order Country"].nunique()
            if "Order Country" in df.columns else 0
        )

        metric_card(
            "🌍",
            "Countries Covered",
            str(countries)
        )

    with col3:
        metric_card(
            "🤖",
            "Prediction Model",
            "XGBoost V2"
        )

    st.write("")

    st.markdown(
        """
        <div class="info-card">
            <h3>🚀 Platform Capabilities</h3>
            <p>
            Explore historical delivery performance, examine
            country-level risk patterns, predict the late-delivery
            risk of a newly entered order, and understand the
            model contributions behind its prediction.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

   


elif page == "Executive Dashboard":

    section_heading(
        "Executive Dashboard",
        "A high-level overview of historical supply chain performance."
    )

    total_records = len(df)

    late_count = (
        int(df["Late_delivery_risk"].sum())
        if "Late_delivery_risk" in df.columns else 0
    )

    late_percentage = (
        late_count / total_records * 100
        if total_records else 0
    )

    sales_col = find_column(df, ["Sales"])

    profit_col = find_column(
        df,
        ["Order Profit Per Order"]
    )

    country_count = (
        df["Order Country"].nunique()
        if "Order Country" in df.columns else 0
    )

    total_sales = (
        pd.to_numeric(df[sales_col], errors="coerce").sum()
        if sales_col else 0
    )

    total_profit = (
        pd.to_numeric(df[profit_col], errors="coerce").sum()
        if profit_col else 0
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card(
            "📦",
            "Total Orders / Records",
            format_number(total_records)
        )

    with c2:
        metric_card(
            "⚠️",
            "Late Delivery Risk",
            f"{late_percentage:.2f}%"
        )

    with c3:
        metric_card(
            "🌍",
            "Order Countries",
            str(country_count)
        )

    with c4:
        metric_card(
            "💰",
            "Total Sales",
            format_currency(total_sales)
        )

    st.write("")

    left, right = st.columns(2)

    with left:

        if "Late_delivery_risk" in df.columns:

            risk_counts = (
                df["Late_delivery_risk"]
                .value_counts()
                .rename(index={
                    0: "No Late Risk",
                    1: "Late Risk"
                })
                .reset_index()
            )

            risk_counts.columns = ["Risk Status", "Records"]

            fig = px.pie(
                risk_counts,
                names="Risk Status",
                values="Records",
                hole=0.58,
                title="Historical Late Delivery Risk"
            )

            st.plotly_chart(
                dark_chart(fig),
                use_container_width=True
            )

    with right:

        if "Shipping Mode" in df.columns:

            shipping = (
                df.groupby("Shipping Mode")
                ["Late_delivery_risk"]
                .mean()
                .mul(100)
                .reset_index()
            )

            shipping.columns = [
                "Shipping Mode",
                "Late Risk Percentage"
            ]

            fig = px.bar(
                shipping,
                x="Shipping Mode",
                y="Late Risk Percentage",
                title="Late Risk by Shipping Mode",
                text_auto=".1f"
            )

            st.plotly_chart(
                dark_chart(fig),
                use_container_width=True
            )

    if "Order Region" in df.columns:

        region = (
            df.groupby("Order Region")
            ["Late_delivery_risk"]
            .mean()
            .mul(100)
            .reset_index()
        )

        region.columns = [
            "Region",
            "Late Risk Percentage"
        ]

        fig = px.bar(
            region.sort_values(
                "Late Risk Percentage",
                ascending=False
            ),
            x="Region",
            y="Late Risk Percentage",
            title="Regional Late Delivery Risk",
            text_auto=".1f"
        )

        st.plotly_chart(
            dark_chart(fig, 450),
            use_container_width=True
        )




elif page == "Global Risk Map":

    section_heading(
        "Global Risk Map",
        "Country-level historical order risk distribution."
    )

    if MAP_PATH.exists():

        with open(MAP_PATH, "r", encoding="utf-8") as file:

            html_content = file.read()

        components.html(
            html_content,
            height=650,
            scrolling=True
        )

       
    else:

        st.warning(
            "Global map HTML was not found at: "
            f"{MAP_PATH}"
        )

        country_data = read_report("country_wise_risk.csv")

        if country_data is not None:

            st.dataframe(
                country_data,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.error(
                "Country-level map and report are unavailable."
            )




elif page == "Historical Analytics":

    section_heading(
        "Historical Analytics",
        "Explore historical trends and risk patterns in the dataset."
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Monthly Trends",
            "Country Analysis",
            "Product Analysis",
            "Shipping Analysis"
        ]
    )

    

    with tab1:

        monthly = read_report("monthly_risk_trend.csv")

        if monthly is not None:

            st.dataframe(
                monthly,
                use_container_width=True,
                hide_index=True
            )

            numeric_cols = monthly.select_dtypes(
                include=np.number
            ).columns.tolist()

            if numeric_cols:

                selected_metric = st.selectbox(
                    "Select metric",
                    numeric_cols
                )

                fig = px.line(
                    monthly,
                    x=monthly.columns[0],
                    y=selected_metric,
                    markers=True,
                    title=f"Monthly Trend: {selected_metric}"
                )

                st.plotly_chart(
                    dark_chart(fig),
                    use_container_width=True
                )

        elif "order date (DateOrders)" in df.columns:

            monthly_df = df.dropna(
                subset=["order date (DateOrders)"]
            ).copy()

            monthly_df["Month"] = (
                monthly_df["order date (DateOrders)"]
                .dt.to_period("M")
                .astype(str)
            )

            trend = (
                monthly_df.groupby("Month")
                ["Late_delivery_risk"]
                .mean()
                .mul(100)
                .reset_index()
            )

            trend.columns = [
                "Month",
                "Late Risk Percentage"
            ]

            fig = px.line(
                trend,
                x="Month",
                y="Late Risk Percentage",
                markers=True,
                title="Monthly Late Delivery Risk"
            )

            st.plotly_chart(
                dark_chart(fig),
                use_container_width=True
            )

        else:

            st.warning("Monthly trend data unavailable.")

   

    with tab2:

        country = read_report("country_wise_risk.csv")

        if country is not None:

            st.dataframe(
                country,
                use_container_width=True,
                hide_index=True
            )

            numeric_cols = country.select_dtypes(
                include=np.number
            ).columns.tolist()

            if numeric_cols:

                selected_metric = st.selectbox(
                    "Country metric",
                    numeric_cols,
                    key="country_metric"
                )

                country_name_col = find_column(
                    country,
                    ["Order Country", "Country"]
                )

                if country_name_col:

                    fig = px.bar(
                        country.nlargest(
                            15,
                            selected_metric
                        ),
                        x=country_name_col,
                        y=selected_metric,
                        title=f"Top Countries: {selected_metric}"
                    )

                    st.plotly_chart(
                        dark_chart(fig),
                        use_container_width=True
                    )

        else:

            st.warning("Country analysis report unavailable.")

   

   
   

    with tab3:

        product = read_report("product_category_risk.csv")

        if product is not None:

            st.dataframe(
                product,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.warning("Product category report unavailable.")

        st.divider()

        st.subheader("📦 Product Category Risk Graph")

        if (
            "Category Name" in df.columns
            and "Late_delivery_risk" in df.columns
        ):

            product_graph = (
                df.groupby("Category Name")
                .agg(
                    Total_Orders=("Late_delivery_risk", "count"),
                    Late_Risk=("Late_delivery_risk", "mean")
                )
                .reset_index()
            )

            product_graph["Late Risk Percentage"] = (
                product_graph["Late_Risk"] * 100
            )

            product_graph = product_graph.sort_values(
                "Late Risk Percentage",
                ascending=False
            )

            fig = px.bar(
                product_graph,
                x="Category Name",
                y="Late Risk Percentage",
                title="Late Delivery Risk by Product Category",
                text="Late Risk Percentage",
                hover_data=["Total_Orders"],
                labels={
                    "Category Name": "Product Category",
                    "Late Risk Percentage": "Late Risk (%)"
                }
            )

            fig.update_traces(
                texttemplate="%{text:.1f}%",
                textposition="outside",
                textfont=dict(color="#FFFFFF")
            )

            fig.update_yaxes(
                range=[
                    0,
                    min(
                        110,
                        product_graph["Late Risk Percentage"].max() + 12
                    )
                ]
            )

            st.plotly_chart(
                dark_chart(fig, 550),
                use_container_width=True
            )

        else:

            st.error(
                "Required columns are missing from the dataset."
            )


  

   
   
    with tab4:

        shipping = read_report("shipping_mode_risk.csv")

        if shipping is not None:

            st.dataframe(
                shipping,
                use_container_width=True,
                hide_index=True
            )

        else:

            shipping = (
                df.groupby("Shipping Mode")
                ["Late_delivery_risk"]
                .mean()
                .mul(100)
                .reset_index()
            )

            shipping.columns = [
                "Shipping Mode",
                "Late Risk Percentage"
            ]

            st.dataframe(
                shipping,
                use_container_width=True,
                hide_index=True
            )

        st.divider()

        st.subheader("🚚 Shipping Mode Risk Graph")

        if (
            "Shipping Mode" in df.columns
            and "Late_delivery_risk" in df.columns
        ):

            shipping_graph = (
                df.groupby("Shipping Mode")
                .agg(
                    Total_Orders=("Late_delivery_risk", "count"),
                    Late_Risk=("Late_delivery_risk", "mean")
                )
                .reset_index()
            )

            shipping_graph["Late Risk Percentage"] = (
                shipping_graph["Late_Risk"] * 100
            )

            shipping_graph = shipping_graph.sort_values(
                "Late Risk Percentage",
                ascending=False
            )

            fig = px.bar(
                shipping_graph,
                x="Shipping Mode",
                y="Late Risk Percentage",
                title="Late Delivery Risk by Shipping Mode",
                text="Late Risk Percentage",
                hover_data=["Total_Orders"],
                labels={
                    "Shipping Mode": "Shipping Mode",
                    "Late Risk Percentage": "Late Risk (%)"
                }
            )

            fig.update_traces(
                texttemplate="%{text:.1f}%",
                textposition="outside",
                textfont=dict(color="#FFFFFF")
            )

            fig.update_yaxes(
                range=[
                    0,
                    min(
                        110,
                        shipping_graph["Late Risk Percentage"].max() + 12
                    )
                ]
            )

            st.plotly_chart(
                dark_chart(fig, 450),
                use_container_width=True
            )

        else:

            st.error(
                "Required columns are missing from the dataset."
            )





elif page == "Order Risk Prediction":

    section_heading(
        "Order Risk Prediction",
        "Enter a new order's details to predict its late-delivery risk."
    )

    
    with st.form("order_prediction_form"):

        st.subheader("📦 Order Information")

        col1, col2 = st.columns(2)

        with col1:

            category = st.selectbox(
                "Product Category",
                get_options(df, "Category Name")
            )

            segment = st.selectbox(
                "Customer Segment",
                get_options(df, "Customer Segment")
            )

            market = st.selectbox(
                "Market",
                get_options(df, "Market")
            )

            region = st.selectbox(
                "Order Region",
                get_options(df, "Order Region")
            )

            country = st.selectbox(
                "Order Country",
                get_options(df, "Order Country")
            )

        with col2:

            shipping_mode = st.selectbox(
                "Shipping Mode",
                get_options(df, "Shipping Mode")
            )

            department = st.selectbox(
                "Department",
                get_options(df, "Department Name")
            )

            scheduled_days = st.number_input(
                "Scheduled Shipping Days",
                min_value=0.0,
                max_value=100.0,
                value=3.0,
                step=1.0
            )

            quantity = st.number_input(
                "Order Quantity",
                min_value=1,
                max_value=10000,
                value=1,
                step=1
            )

            product_price = st.number_input(
                "Product Price",
                min_value=0.0,
                value=100.0,
                step=10.0
            )

        st.subheader("💰 Discount Information")

        col3, col4 = st.columns(2)

        with col3:

            discount = st.number_input(
                "Order Item Discount",
                min_value=0.0,
                value=0.0,
                step=1.0
            )

        with col4:

            discount_rate = st.number_input(
                "Order Item Discount Rate",
                min_value=0.0,
                max_value=1.0,
                value=0.0,
                step=0.01,
                format="%.2f"
            )

        st.subheader("📅 Order Date")

        order_date = st.date_input(
            "Select Order Date",
            value=date(2017, 1, 1)
        )

        submitted = st.form_submit_button(
            "Predict Order Risk",
            use_container_width=True
        )

    if submitted:

        order_details = {

            "Category Name": category,

            "Customer Segment": segment,

            "Market": market,

            "Order Region": region,

            "Order Country": country,

            "Shipping Mode": shipping_mode,

            "Department Name": department,

            "Days for shipment (scheduled)": scheduled_days,

            "Order Item Quantity": quantity,

            "Order Item Product Price": product_price,

            "Order Item Discount": discount,

            "Order Item Discount Rate": discount_rate,

            "order date (DateOrders)": pd.Timestamp(order_date)

        }

        try:

            explain_order = import_explanation_module()

            with st.spinner(
                "Analyzing order and calculating risk..."
            ):

                result = explain_order(order_details)

            st.session_state["prediction_result"] = result

            st.session_state["prediction_order"] = order_details

            st.success("Order prediction completed.")
            st.info(
                "💡 Want to know why this order received this prediction? "
                "Go to the **Order Explanation** page from the sidebar "
                "to explore the main contributing factors."
            )

            probability = float(result["probability"])

            risk_label = str(result["risk_label"])

            st.subheader("Prediction Result")

            col1, col2 = st.columns(2)

            with col1:

                st.markdown(
                    f"""
                    <div class="metric-card">
                        <div class="metric-label">
                        Predicted Risk Category
                        </div>
                        <div class="metric-value"
                        style="font-size:25px;">
                        {risk_label}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            with col2:

                st.markdown(
                    f"""
                    <div class="metric-card">
                        <div class="metric-label">
                        Predicted Risk Probability
                        </div>
                        <div class="metric-value">
                        {probability * 100:.2f}%
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            st.progress(
                min(max(probability, 0.0), 1.0)
            )

            threshold = float(result["threshold"])
                        

            try:
                predicted_risk = int(probability >= threshold)

                save_prediction(
                    order_id=None,
                    late_delivery_risk=predicted_risk,
                    risk_probability=probability,
                    prediction_status="Risk" if predicted_risk == 1 else "No Risk",
                    model_name="XGBoost V2"
                )

                st.success("Prediction saved successfully in database!")

            except Exception as db_error:
                st.error(f"Database saving failed: {db_error}")

            

            if probability >= threshold:

                st.warning(
                    "The model classifies this order as having "
                    "late-delivery risk."
                )

            else:

                st.success(
                    "The model classifies this order as not having "
                    "late-delivery risk."
                )

               
        except Exception as error:

            st.error(
                f"Prediction failed: {error}"
            )

            st.exception(error)




elif page == "Order Explanation":

    section_heading(
        "Individual Order Explanation",
        "Understand which input features contributed to the prediction."
    )

    if "prediction_result" not in st.session_state:

        st.warning(
            "No prediction is available yet. "
            "First submit an order in Order Risk Prediction."
        )

    else:

        result = st.session_state["prediction_result"]

        probability = float(result["probability"])

        st.subheader("Order Prediction Summary")

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Risk Classification",
                str(result["risk_label"])
            )

        with col2:

            st.metric(
                "Predicted Risk Probability",
                f"{probability * 100:.2f}%"
            )

        with col3:

            st.metric(
                "Classification Threshold",
                f"{float(result['threshold']):.2f}"
            )

        st.divider()

        st.subheader("🔍 Main Contributing Factors")

        factors = result.get("top_factors")

        if factors is not None:

            if isinstance(factors, pd.DataFrame):

                if not factors.empty:

                    st.dataframe(
                        factors,
                        use_container_width=True,
                        hide_index=True
                    )

            elif isinstance(factors, list):

                if factors:

                    st.dataframe(
                        pd.DataFrame(factors),
                        use_container_width=True,
                        hide_index=True
                    )

            else:

                st.write(factors)

        else:

            st.warning(
                "No top contributing factors were returned."
            )

        

        all_contributions = result.get(
            "all_contributions"
        )

        if isinstance(all_contributions, pd.DataFrame):

            if not all_contributions.empty:

                st.subheader(
                    "Feature Contribution Analysis"
                )

                contribution_col = find_column(
                    all_contributions,
                    ["Contribution"]
                )

                feature_col = find_column(
                    all_contributions,
                    ["Feature"]
                )

                if contribution_col and feature_col:

                    chart_data = all_contributions.copy()

                    chart_data[contribution_col] = pd.to_numeric(
                        chart_data[contribution_col],
                        errors="coerce"
                    )

                    chart_data = chart_data.dropna(
                        subset=[contribution_col]
                    )

                    chart_data = chart_data.reindex(
                        chart_data[contribution_col]
                        .abs()
                        .sort_values(ascending=False)
                        .index
                    ).head(15)

                    fig = px.bar(
                        chart_data,
                        x=contribution_col,
                        y=feature_col,
                        orientation="h",
                        title="Top 15 Model Feature Contributions",
                        color=contribution_col,
                        color_continuous_scale=[
                            "#287BCB",
                            "#64A5FF",
                            "#F59E0B"
                        ]
                    )

                    fig.update_layout(
                        yaxis=dict(
                            categoryorder="total ascending"
                        )
                    )

                    st.plotly_chart(
                        dark_chart(fig, 550),
                        use_container_width=True
                    )

                    

        st.divider()

        st.subheader("Order Details")

        order_details = st.session_state.get(
            "prediction_order",
            {}
        )

        if order_details:

            st.dataframe(
                pd.DataFrame(
                    list(order_details.items()),
                    columns=["Feature", "Entered Value"]
                ),
                use_container_width=True,
                hide_index=True
            )

        if st.button("Clear Current Prediction"):

            st.session_state.pop(
                "prediction_result",
                None
            )

            st.session_state.pop(
                "prediction_order",
                None
            )

            st.rerun()



elif page == "Data & Model Insights":

    section_heading(
        "Data & Model Insights",
        "Dataset quality, model configuration and evaluation information."
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "Dataset Overview",
            "Model Information",
            "Model Performance"
        ]
    )

   
    with tab1:

        st.subheader("Dataset Summary")

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Records",
                format_number(df.shape[0])
            )

        with col2:

            st.metric(
                "Columns",
                str(df.shape[1])
            )

        with col3:

            st.metric(
                "Duplicate Rows",
                format_number(df.duplicated().sum())
            )

        st.write("")

        missing = (
            df.isnull()
            .sum()
            .reset_index()
        )

        missing.columns = [
            "Column",
            "Missing Values"
        ]

        missing = missing[
            missing["Missing Values"] > 0
        ]

        st.subheader("Missing Value Analysis")

        if missing.empty:

            st.success(
                "No missing values found in the loaded dataset."
            )

        else:

            st.dataframe(
                missing,
                use_container_width=True,
                hide_index=True
            )

        st.subheader("Dataset Preview")

        st.dataframe(
            df.head(20),
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Data Description")

        st.dataframe(
            df.describe(include="all").T,
            use_container_width=True
        )

   

    with tab2:

        st.subheader("XGBoost Model Configuration")

        st.write(
            "**Model Type:** XGBoost Classifier"
        )

        st.write(
            "**Model Version:** V2"
        )

        st.write(
            "**Prediction Target:** Late_delivery_risk"
        )

        st.write(
            f"**Classification Threshold:** "
            f"{float(artifact.get('threshold', 0.34)):.2f}"
        )

        features = artifact.get(
            "feature_columns",
            artifact.get("feature_cols", [])
        )

        st.write(
            f"**Encoded Model Features:** {len(features)}"
        )

        with st.expander("View Model Features"):

            st.write(features)

        importance_path = (
            MODEL_REPORT_DIR /
            "v2_feature_importance.csv"
        )

        if importance_path.exists():

            importance = pd.read_csv(
                importance_path
            )

            st.subheader("Model Feature Importance")

            st.dataframe(
                importance.head(20),
                use_container_width=True,
                hide_index=True
            )

    
    with tab3:

        st.subheader("Test Set Model Performance")

        metrics_path = (
            MODEL_REPORT_DIR /
            "v2_xgboost_metrics.csv"
        )

        if metrics_path.exists():

            metrics = pd.read_csv(metrics_path)

            st.dataframe(
                metrics,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.warning(
                "V2 model metrics report not found."
            )

        confusion_path = (
            MODEL_REPORT_DIR /
            "v2_confusion_matrix.csv"
        )

        if confusion_path.exists():

            confusion = pd.read_csv(
                confusion_path,
                index_col=0
            )

            st.subheader("Confusion Matrix")

            st.dataframe(
                confusion,
                use_container_width=True
            )

            if confusion.shape == (2, 2):

                fig = px.imshow(
                    confusion,
                    text_auto=True,
                    aspect="auto",
                    title="Test Set Confusion Matrix",
                    labels={
                        "x": "Predicted Class",
                        "y": "Actual Class",
                        "color": "Records"
                    }
                )

                st.plotly_chart(
                    dark_chart(fig),
                    use_container_width=True
                )

       




st.markdown("<br><hr>", unsafe_allow_html=True)

st.markdown(
    """
    <div style="
        text-align:center;
        color:#64748B;
        font-size:12px;
        padding:10px;
    ">
        Global Supply Chain Risk Intelligence Platform
        <br>
        Powered by Python, Streamlit, XGBoost and Plotly
    </div>
    """,
    unsafe_allow_html=True
)
