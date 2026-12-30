import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    brier_score_loss
)

# 1. Load dataset
df = pd.read_csv("data/customers.csv")

# 2. Feature engineering
df["charges_per_tenure"] = (
    df["total_charges_usd"] /
    df["tenure_months"].replace(0, np.nan)
)

df["service_count"] = (
    df["security_service"] +
    df["streaming_service"] +
    df["internet_service"].ne("none").astype(int)
)

# 3. Separate dataset
features = [
    "tenure_months",
    "contract",
    "internet_service",
    "monthly_charges_usd",
    "total_charges_usd",
    "security_service",
    "streaming_service",
    "failed_payments_90d",
    "charges_per_tenure",
    "service_count"
]

target = "churn_30d"

train = df[df["split"] == "train"]
validation = df[df["split"] == "validation"]
test = df[df["split"] == "test"]

X_train = train[features]
y_train = train[target]

X_val = validation[features]
y_val = validation[target]

X_test = test[features]
y_test = test[target]

# 4. Identify feature types
numeric_features = X_train.select_dtypes(
    include=np.number
).columns.tolist()

categorical_features = X_train.select_dtypes(
    exclude=np.number
).columns.tolist()

# 5. Preprocessing
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_features),
    ("cat", categorical_pipeline, categorical_features)
])

# 6. Define models
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=100,
        random_state=42
    )
}

# 7. Cross-validation
class_counts = y_train.value_counts()

folds = min(5, int(class_counts.min()))

if folds < 2:
    raise ValueError("Not enough examples in each class for cross-validation.")

cv = StratifiedKFold(
    n_splits=folds,
    shuffle=True,
    random_state=42
)

results = []

# 8. Train and evaluate
for name, model in models.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring="roc_auc"
    )

    pipeline.fit(X_train, y_train)

    val_prob = pipeline.predict_proba(X_val)[:, 1]

    # Select threshold using validation F1
    thresholds = np.arange(0.10, 0.91, 0.01)

    best_threshold = max(
        thresholds,
        key=lambda t: f1_score(
            y_val,
            (val_prob >= t).astype(int),
            zero_division=0
        )
    )

    val_pred = (val_prob >= best_threshold).astype(int)

    results.append({
        "Model": name,
        "CV ROC-AUC": scores.mean(),
        "Validation ROC-AUC": roc_auc_score(y_val, val_prob),
        "Validation F1": f1_score(y_val, val_pred),
        "Threshold": best_threshold
    })

    print("\n", name)
    print("Cross-validation ROC-AUC:", scores.mean())
    print("Validation ROC-AUC:", roc_auc_score(y_val, val_prob))
    print("Validation F1:", f1_score(y_val, val_pred))

# 9. Compare models
comparison = pd.DataFrame(results)

print("\nMODEL COMPARISON")
print(comparison.to_string(index=False))

# 10. Select model using validation ROC-AUC
best_name = comparison.sort_values(
    "Validation ROC-AUC",
    ascending=False
).iloc[0]["Model"]

best_model = models[best_name]

final_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", best_model)
])

final_pipeline.fit(
    pd.concat([X_train, X_val]),
    pd.concat([y_train, y_val])
)

threshold = comparison.loc[
    comparison["Model"] == best_name,
    "Threshold"
].iloc[0]

# 11. Final test evaluation
test_prob = final_pipeline.predict_proba(X_test)[:, 1]
test_pred = (test_prob >= threshold).astype(int)

print("\nFINAL TEST RESULTS")
print("Selected model:", best_name)
print("Threshold:", threshold)
print("ROC-AUC:", roc_auc_score(y_test, test_prob))
print("PR-AUC:", average_precision_score(y_test, test_prob))
print("Precision:", precision_score(y_test, test_pred, zero_division=0))
print("Recall:", recall_score(y_test, test_pred, zero_division=0))
print("F1 Score:", f1_score(y_test, test_pred, zero_division=0))
print("Brier Score:", brier_score_loss(y_test, test_prob))
# 12. Feature Importance
from sklearn.inspection import permutation_importance

importance = permutation_importance(
    final_pipeline,
    X_test,
    y_test,
    n_repeats=10,
    random_state=42,
    scoring="roc_auc"
)

feature_importance = pd.DataFrame({
    "Feature": features,
    "Importance": importance.importances_mean
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFEATURE IMPORTANCE")
print(feature_importance.to_string(index=False))

feature_importance.to_csv("feature_importance.csv", index=False)
# 13. Missing Value Audit

print("\nMISSING VALUE AUDIT")

print("Total missing values:")
print(df.isnull().sum())

print("\nZero-tenure customers:")
print(df[df["tenure_months"] == 0][
    ["customer_id", "tenure_months", "total_charges_usd"]
])

print("\nMissing total charges:")
print(df["total_charges_usd"].isnull().sum())

# 14. Error Analysis

test_results = X_test.copy()

test_results["Actual"] = y_test.values
test_results["Predicted"] = test_pred

test_results["Error_Type"] = "Correct"

test_results.loc[
    (test_results["Actual"] == 1) &
    (test_results["Predicted"] == 0),
    "Error_Type"
] = "False Negative"

test_results.loc[
    (test_results["Actual"] == 0) &
    (test_results["Predicted"] == 1),
    "Error_Type"
] = "False Positive"

print("\nERROR ANALYSIS")
print(test_results["Error_Type"].value_counts())

test_results.to_csv("error_analysis.csv", index=False)

print("\nError analysis saved successfully!")
