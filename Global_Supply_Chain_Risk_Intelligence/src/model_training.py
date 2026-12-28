
import os
import joblib
import numpy as np
import pandas as pd

from xgboost import XGBClassifier




DATA_PATH = "data/processed/dataco_cleaned.csv"

MODEL_DIR = "models"
REPORT_DIR = "reports/model"


MODEL_PATH = os.path.join(
    MODEL_DIR,
    "xgboost_supply_chain_model_v2.joblib"
)

TARGET = "Late_delivery_risk"
DATE_COL = "order date (DateOrders)"

RANDOM_STATE = 42

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)




print("\nLoading dataset...")

df = pd.read_csv(DATA_PATH)

print("Original dataset shape:", df.shape)

if TARGET not in df.columns:
    raise ValueError(f"Target column '{TARGET}' not found.")

if DATE_COL not in df.columns:
    raise ValueError(f"Date column '{DATE_COL}' not found.")

df[DATE_COL] = pd.to_datetime(
    df[DATE_COL],
    errors="coerce"
)

df[TARGET] = pd.to_numeric(
    df[TARGET],
    errors="coerce"
)

df = df.dropna(
    subset=[DATE_COL, TARGET]
).copy()

df[TARGET] = df[TARGET].astype(int)

if not set(df[TARGET].unique()).issubset({0, 1}):
    raise ValueError("Target must contain only 0 and 1.")

df = df.sort_values(
    DATE_COL
).reset_index(drop=True)

print("Usable records:", len(df))

print("\nTarget distribution:")
print(df[TARGET].value_counts())




categorical_candidates = [
    "Category Name",
    "Customer Segment",
    "Market",
    "Order Region",
    "Order Country",
    "Shipping Mode",
    "Department Name"
]

numeric_candidates = [
    "Days for shipment (scheduled)",
    "Order Item Quantity",
    "Order Item Product Price",
    "Order Item Discount",
    "Order Item Discount Rate"
]


df["Order_Year"] = df[DATE_COL].dt.year
df["Order_Month"] = df[DATE_COL].dt.month
df["Order_Day"] = df[DATE_COL].dt.day
df["Order_Weekday"] = df[DATE_COL].dt.day_of_week

numeric_candidates += [
    "Order_Year",
    "Order_Month",
    "Order_Day",
    "Order_Weekday"
]

categorical_cols = [
    col for col in categorical_candidates
    if col in df.columns
]

numeric_cols = [
    col for col in numeric_candidates
    if col in df.columns
]

feature_cols = categorical_cols + numeric_cols

if not feature_cols:
    raise ValueError("No usable feature columns found.")

print("\nCategorical features:")
print(categorical_cols)

print("\nNumeric features:")
print(numeric_cols)

print("\nTotal selected features:", len(feature_cols))





total_records = len(df)

train_end = int(total_records * 0.70)
validation_end = int(total_records * 0.80)

train_df = df.iloc[:train_end].copy()

validation_df = df.iloc[
    train_end:validation_end
].copy()

test_df = df.iloc[
    validation_end:
].copy()

if min(
    len(train_df),
    len(validation_df),
    len(test_df)
) == 0:
    raise ValueError("One of the data splits is empty.")

print("\n========== DATA SPLIT ==========")

print("Training records:", len(train_df))
print("Validation records:", len(validation_df))
print("Testing records:", len(test_df))

for name, data in [
    ("Training", train_df),
    ("Validation", validation_df),
    ("Testing", test_df)
]:
    print(
        f"{name} period:",
        data[DATE_COL].min(),
        "to",
        data[DATE_COL].max()
    )

    print(
        f"{name} target distribution:",
        data[TARGET].value_counts().to_dict()
    )




X_train_raw = train_df[feature_cols].copy()
X_validation_raw = validation_df[feature_cols].copy()
X_test_raw = test_df[feature_cols].copy()

y_train = train_df[TARGET].to_numpy()
y_validation = validation_df[TARGET].to_numpy()
y_test = test_df[TARGET].to_numpy()




numeric_medians = {}

for col in numeric_cols:

    X_train_raw[col] = pd.to_numeric(
        X_train_raw[col],
        errors="coerce"
    )

    X_validation_raw[col] = pd.to_numeric(
        X_validation_raw[col],
        errors="coerce"
    )

    X_test_raw[col] = pd.to_numeric(
        X_test_raw[col],
        errors="coerce"
    )

    median_value = X_train_raw[col].median()

    if pd.isna(median_value):
        median_value = 0

    numeric_medians[col] = float(median_value)

    X_train_raw[col] = X_train_raw[col].fillna(
        median_value
    )

    X_validation_raw[col] = (
        X_validation_raw[col].fillna(median_value)
    )

    X_test_raw[col] = X_test_raw[col].fillna(
        median_value
    )




for col in categorical_cols:

    X_train_raw[col] = (
        X_train_raw[col]
        .fillna("Unknown")
        .astype(str)
    )

    X_validation_raw[col] = (
        X_validation_raw[col]
        .fillna("Unknown")
        .astype(str)
    )

    X_test_raw[col] = (
        X_test_raw[col]
        .fillna("Unknown")
        .astype(str)
    )




X_train = pd.get_dummies(
    X_train_raw,
    columns=categorical_cols,
    dtype=np.uint8
)

X_validation = pd.get_dummies(
    X_validation_raw,
    columns=categorical_cols,
    dtype=np.uint8
)

X_test = pd.get_dummies(
    X_test_raw,
    columns=categorical_cols,
    dtype=np.uint8
)



feature_columns = X_train.columns.tolist()

X_validation = X_validation.reindex(
    columns=feature_columns,
    fill_value=0
)

X_test = X_test.reindex(
    columns=feature_columns,
    fill_value=0
)

print("\n========== PREPROCESSING ==========")

print("Training shape:", X_train.shape)
print("Validation shape:", X_validation.shape)
print("Testing shape:", X_test.shape)




print("\nTraining XGBoost model...")

model = XGBClassifier(
    n_estimators=400,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1,
    objective="binary:logistic",
    eval_metric="logloss",
    tree_method="hist",
    random_state=RANDOM_STATE,
    n_jobs=-1
)

model.fit(
    X_train,
    y_train
)

print("XGBoost training completed.")




def calculate_auc(y_actual, probabilities):

    positives = probabilities[y_actual == 1]
    negatives = probabilities[y_actual == 0]

    if len(positives) == 0 or len(negatives) == 0:
        return float("nan")

    combined = np.concatenate([
        positives,
        negatives
    ])

    ranks = pd.Series(combined).rank(
        method="average"
    ).to_numpy()

    positive_ranks = ranks[:len(positives)]

    auc = (
        positive_ranks.sum()
        - len(positives) * (len(positives) + 1) / 2
    ) / (
        len(positives) * len(negatives)
    )

    return float(auc)


def calculate_metrics(y_actual, probabilities, threshold):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tp = int(
        np.sum((y_actual == 1) & (predictions == 1))
    )

    tn = int(
        np.sum((y_actual == 0) & (predictions == 0))
    )

    fp = int(
        np.sum((y_actual == 0) & (predictions == 1))
    )

    fn = int(
        np.sum((y_actual == 1) & (predictions == 0))
    )

    accuracy = (tp + tn) / max(len(y_actual), 1)

    precision = tp / max(tp + fp, 1)

    recall = tp / max(tp + fn, 1)

    f1 = (
        2 * precision * recall
        / max(precision + recall, 1e-12)
    )

    roc_auc = calculate_auc(
        y_actual,
        probabilities
    )

    return {
        "Threshold": float(threshold),
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "ROC_AUC": roc_auc,
        "True_Negatives": tn,
        "False_Positives": fp,
        "False_Negatives": fn,
        "True_Positives": tp
    }



print("\nFinding the best threshold using validation data...")

validation_probabilities = model.predict_proba(
    X_validation
)[:, 1]

threshold_results = []

for threshold in np.arange(0.20, 0.801, 0.01):

    result = calculate_metrics(
        y_validation,
        validation_probabilities,
        threshold
    )

    threshold_results.append(result)

threshold_df = pd.DataFrame(
    threshold_results
)



threshold_df = threshold_df.sort_values(
    by=["F1_Score", "Recall"],
    ascending=[False, False]
).reset_index(drop=True)

best_threshold = float(
    threshold_df.iloc[0]["Threshold"]
)

print("\nBest validation threshold:", round(best_threshold, 2))

print(
    "Validation F1:",
    round(threshold_df.iloc[0]["F1_Score"], 4)
)

print(
    "Validation Recall:",
    round(threshold_df.iloc[0]["Recall"], 4)
)

threshold_df.to_csv(
    os.path.join(
        REPORT_DIR,
        "v2_threshold_tuning.csv"
    ),
    index=False
)




print("\nEvaluating on untouched test data...")

test_probabilities = model.predict_proba(
    X_test
)[:, 1]


metrics_050 = calculate_metrics(
    y_test,
    test_probabilities,
    0.50
)


metrics_tuned = calculate_metrics(
    y_test,
    test_probabilities,
    best_threshold
)

metrics_050["Evaluation"] = "Test - Threshold 0.50"

metrics_tuned["Evaluation"] = "Test - Validation Tuned Threshold"

metrics_df = pd.DataFrame([
    metrics_050,
    metrics_tuned
])

print("\n========== FINAL TEST RESULTS ==========")

for result in [metrics_050, metrics_tuned]:

    print("\n", result["Evaluation"])

    print(f"Threshold : {result['Threshold']:.2f}")
    print(f"Accuracy  : {result['Accuracy']:.4f}")
    print(f"Precision : {result['Precision']:.4f}")
    print(f"Recall    : {result['Recall']:.4f}")
    print(f"F1 Score  : {result['F1_Score']:.4f}")
    print(f"ROC-AUC   : {result['ROC_AUC']:.4f}")

    print("\nConfusion Matrix:")

    print(np.array([
        [
            result["True_Negatives"],
            result["False_Positives"]
        ],
        [
            result["False_Negatives"],
            result["True_Positives"]
        ]
    ]))




metrics_df.to_csv(
    os.path.join(
        REPORT_DIR,
        "v2_xgboost_metrics.csv"
    ),
    index=False
)




tn = metrics_tuned["True_Negatives"]
fp = metrics_tuned["False_Positives"]
fn = metrics_tuned["False_Negatives"]
tp = metrics_tuned["True_Positives"]

confusion = pd.DataFrame(
    [
        [tn, fp],
        [fn, tp]
    ],
    index=[
        "Actual No Risk",
        "Actual Risk"
    ],
    columns=[
        "Predicted No Risk",
        "Predicted Risk"
    ]
)

confusion.to_csv(
    os.path.join(
        REPORT_DIR,
        "v2_confusion_matrix.csv"
    )
)



importance = pd.DataFrame({
    "Feature": feature_columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

importance.to_csv(
    os.path.join(
        REPORT_DIR,
        "v2_feature_importance.csv"
    ),
    index=False
)




model_artifact = {
    "model": model,

    "feature_columns": feature_columns,

    "feature_cols": feature_cols,

    "categorical_cols": categorical_cols,

    "numeric_cols": numeric_cols,

    "numeric_medians": numeric_medians,

    "threshold": best_threshold,

    "target": TARGET,

    "date_column": DATE_COL,

    "model_version": "v2",

    "training_split": 0.70,

    "validation_split": 0.10,

    "testing_split": 0.20
}

joblib.dump(
    model_artifact,
    MODEL_PATH
)

print("\nModel saved:", MODEL_PATH)

print("\nV2 reports saved in:", REPORT_DIR)

print("\n========== TRAINING COMPLETED ==========")
