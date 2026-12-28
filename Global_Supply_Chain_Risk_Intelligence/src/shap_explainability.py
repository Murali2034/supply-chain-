
import os
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb




MODEL_PATH = "models/xgboost_supply_chain_model_v2.joblib"




def load_model():

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    artifact = joblib.load(MODEL_PATH)

    return artifact




def prepare_order(order_details, artifact):

    categorical_cols = artifact["categorical_cols"]
    numeric_cols = artifact["numeric_cols"]
    feature_cols = artifact["feature_cols"]

    date_col = artifact["date_column"]
    medians = artifact["numeric_medians"]
    feature_columns = artifact["feature_columns"]

    order = pd.DataFrame([order_details])

    # Validate required raw inputs
    required_cols = [
        col for col in feature_cols
        if col not in [
            "Order_Year",
            "Order_Month",
            "Order_Day",
            "Order_Weekday"
        ]
    ]

    missing = [
        col for col in required_cols
        if col not in order.columns
    ]

    if date_col not in order.columns:
        missing.append(date_col)

    if missing:
        raise ValueError(
            f"Missing order details: {missing}"
        )

    
    order[date_col] = pd.to_datetime(
        order[date_col],
        errors="coerce"
    )

    if order[date_col].isna().any():
        raise ValueError("Invalid order date.")

    order["Order_Year"] = order[date_col].dt.year
    order["Order_Month"] = order[date_col].dt.month
    order["Order_Day"] = order[date_col].dt.day
    order["Order_Weekday"] = (
        order[date_col].dt.day_of_week
    )

    order = order[feature_cols].copy()

   
    for col in numeric_cols:

        order[col] = pd.to_numeric(
            order[col],
            errors="coerce"
        )

        order[col] = order[col].fillna(
            medians[col]
        )

    
    for col in categorical_cols:

        order[col] = (
            order[col]
            .fillna("Unknown")
            .astype(str)
        )

    
    encoded = pd.get_dummies(
        order,
        columns=categorical_cols,
        dtype=np.uint8
    )

    encoded = encoded.reindex(
        columns=feature_columns,
        fill_value=0
    )

    return encoded




def calculate_contributions(encoded, artifact):

    model = artifact["model"]

    booster = model.get_booster()

    dmatrix = xgb.DMatrix(
        encoded,
        feature_names=artifact["feature_columns"]
    )

    contributions = booster.predict(
        dmatrix,
        pred_contribs=True
    )[0]

    # Last value is the base contribution
    feature_contributions = contributions[:-1]

    base_value = float(contributions[-1])

    return feature_contributions, base_value



def group_contributions(
    contributions,
    encoded,
    artifact,
    order_details
):

    feature_columns = artifact["feature_columns"]

    categorical_cols = artifact["categorical_cols"]
    numeric_cols = artifact["numeric_cols"]

    grouped = []

    for original_feature in (
        categorical_cols + numeric_cols
    ):

        matching_indices = []

        if original_feature in numeric_cols:

            if original_feature in feature_columns:
                matching_indices = [
                    feature_columns.index(original_feature)
                ]

        else:

            prefix = original_feature + "_"

            matching_indices = [
                i for i, col in enumerate(feature_columns)
                if col.startswith(prefix)
            ]

        if not matching_indices:
            continue

        contribution = float(
            sum(contributions[i] for i in matching_indices)
        )

        grouped.append({
            "Feature": original_feature,
            "Order Value": (
                order_details.get(original_feature)
                if original_feature in order_details
                else None
            ),
            "Contribution": contribution,
            "Direction": (
                "Increases risk"
                if contribution > 0
                else "Decreases risk"
                if contribution < 0
                else "No contribution"
            )
        })

    result = pd.DataFrame(grouped)

    result["Absolute Contribution"] = (
        result["Contribution"].abs()
    )

    result = result.sort_values(
        "Absolute Contribution",
        ascending=False
    ).reset_index(drop=True)

    return result




def explain_order(order_details):

    artifact = load_model()

    model = artifact["model"]

    threshold = artifact["threshold"]

   
    encoded = prepare_order(
        order_details,
        artifact
    )

   
    probability = float(
        model.predict_proba(encoded)[0, 1]
    )

    prediction = int(
        probability >= threshold
    )

    risk_label = (
        "Late Delivery Risk"
        if prediction == 1
        else "Low Late Delivery Risk"
    )

    
    contributions, base_value = calculate_contributions(
        encoded,
        artifact
    )

   
    explanation = group_contributions(
        contributions,
        encoded,
        artifact,
        order_details
    )

    top_five = explanation.head(5).copy()

    increasing = explanation[
        explanation["Contribution"] > 0
    ].head(5).copy()

    decreasing = explanation[
        explanation["Contribution"] < 0
    ].head(5).copy()

    return {
        "risk_label": risk_label,
        "prediction": prediction,
        "probability": probability,
        "threshold": threshold,
        "base_value": base_value,
        "top_factors": top_five,
        "increasing_factors": increasing,
        "decreasing_factors": decreasing,
        "all_contributions": explanation
    }



if __name__ == "__main__":

    print("\nIndividual Order Risk Explanation")
    print("----------------------------------")

    print(
        "This module is ready to receive "
        "order details from the dashboard."
    )
