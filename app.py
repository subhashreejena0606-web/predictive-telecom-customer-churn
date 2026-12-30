from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

BASE = Path(__file__).resolve().parent
DATA_PATH = BASE / "data" / "customers.csv"

st.set_page_config(
    page_title="Telecom Churn Intelligence",
    page_icon="📡",
    layout="wide"
)

FEATURES = [
    "tenure_months", "contract", "internet_service",
    "monthly_charges_usd", "total_charges_usd",
    "security_service", "streaming_service",
    "failed_payments_90d", "charges_per_tenure", "service_count"
]
TARGET = "churn_30d"


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


def add_features(frame):
    frame = frame.copy()
    frame["charges_per_tenure"] = (
        frame["total_charges_usd"] /
        frame["tenure_months"].replace(0, np.nan)
    )
    frame["service_count"] = (
        frame["security_service"] +
        frame["streaming_service"] +
        frame["internet_service"].ne("none").astype(int)
    )
    return frame


@st.cache_resource
def train_model():
    df = add_features(load_data())
    train = df[df["split"] == "train"]
    validation = df[df["split"] == "validation"]

    X_train, y_train = train[FEATURES], train[TARGET]
    X_val, y_val = validation[FEATURES], validation[TARGET]

    numeric = X_train.select_dtypes(include=np.number).columns.tolist()
    categorical = X_train.select_dtypes(exclude=np.number).columns.tolist()

    preprocessor = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), numeric),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical)
    ])

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=42
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100, random_state=42
        )
    }

    class_counts = y_train.value_counts()
    folds = min(5, int(class_counts.min()))
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)

    candidates = []
    for name, estimator in models.items():
        pipe = Pipeline([
            ("preprocessor", preprocessor),
            ("model", estimator)
        ])
        cv_auc = cross_val_score(
            pipe, X_train, y_train, cv=cv, scoring="roc_auc"
        ).mean()
        pipe.fit(X_train, y_train)
        val_prob = pipe.predict_proba(X_val)[:, 1]
        threshold_grid = np.arange(0.10, 0.91, 0.01)
        threshold = max(
            threshold_grid,
            key=lambda t: f1_score(
                y_val, (val_prob >= t).astype(int), zero_division=0
            )
        )
        candidates.append({
            "name": name,
            "cv_auc": cv_auc,
            "val_auc": roc_auc_score(y_val, val_prob),
            "threshold": float(threshold),
            "estimator": estimator
        })

    best = max(candidates, key=lambda item: item["val_auc"])
    final_pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("model", best["estimator"])
    ])
    combined = pd.concat([train, validation])
    final_pipe.fit(combined[FEATURES], combined[TARGET])
    return final_pipe, best, pd.DataFrame(
        [{k: v for k, v in row.items() if k != "estimator"}
         for row in candidates]
    )


df = load_data()
model, selected, comparison = train_model()

st.title("📡 Telecom Churn Intelligence")
st.caption("Predictive customer churn analysis | Educational project using synthetic data")

with st.sidebar:
    st.header("Navigation")
    page = st.radio(
        "Choose a page",
        ["Dashboard", "Predict Customer Churn", "Model Insights", "About Project"]
    )
    st.divider()
    st.caption("Dataset: 320 synthetic customer records")

if page == "Dashboard":
    st.subheader("Customer Overview")
    total = len(df)
    churned = int(df[TARGET].sum())
    churn_rate = churned / total if total else 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total customer records", f"{total:,}")
    c2.metric("Churn records", f"{churned:,}")
    c3.metric("Overall churn rate", f"{churn_rate:.1%}")
    c4.metric("Selected model", selected["name"])

    left, right = st.columns(2)
    with left:
        st.markdown("#### Churn distribution")
        counts = df[TARGET].map({0: "Retained", 1: "Churned"}).value_counts()
        fig, ax = plt.subplots()
        counts.plot(kind="bar", ax=ax)
        ax.set_xlabel("Customer status")
        ax.set_ylabel("Number of records")
        ax.tick_params(axis="x", rotation=0)
        st.pyplot(fig)
        plt.close(fig)

    with right:
        st.markdown("#### Churn by contract")
        contract_rates = df.groupby("contract")[TARGET].mean().sort_values()
        fig, ax = plt.subplots()
        (contract_rates * 100).plot(kind="bar", ax=ax)
        ax.set_ylabel("Churn rate (%)")
        ax.set_xlabel("Contract type")
        ax.tick_params(axis="x", rotation=0)
        st.pyplot(fig)
        plt.close(fig)

    st.info(
        "The dataset is synthetic and intended for academic demonstration. "
        "Its churn rates do not represent a real telecom company."
    )

elif page == "Predict Customer Churn":
    st.subheader("Individual Customer Risk Prediction")
    st.write("Enter the customer's details and select **Predict churn risk**.")

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        with col1:
            tenure = st.number_input("Tenure (months)", min_value=0, max_value=120, value=12)
            contract = st.selectbox("Contract type", ["monthly", "annual", "two_year"])
            internet = st.selectbox("Internet service", ["dsl", "fiber", "none"])
            monthly = st.number_input("Monthly charges (USD)", min_value=0.0, max_value=1000.0, value=65.0)
            total = st.number_input("Total charges (USD)", min_value=0.0, max_value=100000.0, value=780.0)
        with col2:
            security = st.selectbox("Security service", [0, 1], format_func=lambda x: "Yes" if x else "No")
            streaming = st.selectbox("Streaming service", [0, 1], format_func=lambda x: "Yes" if x else "No")
            failed = st.number_input("Failed payments in last 90 days", min_value=0, max_value=30, value=0)
            st.caption("Use the customer's current account information.")
        submitted = st.form_submit_button("Predict churn risk", type="primary")

    if submitted:
        customer = pd.DataFrame([{
            "tenure_months": tenure,
            "contract": contract,
            "internet_service": internet,
            "monthly_charges_usd": monthly,
            "total_charges_usd": total,
            "security_service": security,
            "streaming_service": streaming,
            "failed_payments_90d": failed
        }])
        customer = add_features(customer)
        probability = float(model.predict_proba(customer[FEATURES])[:, 1][0])
        risk = "High" if probability >= 0.60 else "Medium" if probability >= 0.30 else "Low"

        st.divider()
        st.subheader("Prediction result")
        a, b = st.columns(2)
        a.metric("Estimated churn probability", f"{probability:.1%}")
        b.metric("Risk category", risk)
        st.progress(min(max(probability, 0.0), 1.0))
        if risk == "High":
            st.warning("Higher predicted churn risk. Consider reviewing the customer's service experience and offering appropriate retention support.")
        elif risk == "Medium":
            st.info("Moderate predicted churn risk. Monitor the account and check for service or billing concerns.")
        else:
            st.success("Lower predicted churn risk. Continue normal customer support and monitoring.")
        st.caption(
            "This is a model estimate, not a certainty. Risk bands are illustrative "
            "dashboard categories and are not validated business policies."
        )

elif page == "Model Insights":
    st.subheader("Model evaluation and insights")
    st.write(f"**Selected model:** {selected['name']}")
    st.write(f"**Decision threshold:** {selected['threshold']:.2f}")
    st.write("Models were compared using training cross-validation and validation ROC-AUC.")

    st.markdown("#### Model comparison")
    st.dataframe(comparison, use_container_width=True, hide_index=True)

    for filename, title in [
        ("model_comparison.png", "Model comparison chart"),
        ("feature_importance.png", "Feature importance"),
        ("confusion_matrix.png", "Confusion matrix"),
    ]:
        image_path = BASE / filename
        if image_path.exists():
            st.markdown(f"#### {title}")
            st.image(str(image_path), use_container_width=True)

    fi_path = BASE / "feature_importance.csv"
    if fi_path.exists():
        st.markdown("#### Feature importance values")
        st.dataframe(pd.read_csv(fi_path), use_container_width=True, hide_index=True)

    err_path = BASE / "error_analysis.csv"
    if err_path.exists():
        errors = pd.read_csv(err_path)
        st.markdown("#### Test-set error summary")
        st.dataframe(
            errors["Error_Type"].value_counts().rename_axis("Error type")
            .reset_index(name="Count"),
            use_container_width=True,
            hide_index=True
        )

elif page == "About Project":
    st.subheader("About the project")
    st.write(
        "This application demonstrates a machine-learning workflow for estimating "
        "whether a telecom customer may churn within the next 30 days."
    )
    st.markdown("""
    **Workflow**
    1. Load the synthetic customer dataset.
    2. Create derived features such as charges per tenure and service count.
    3. Impute missing values, scale numeric variables and encode categorical variables.
    4. Compare Logistic Regression, Random Forest and Gradient Boosting.
    5. Select the model using validation ROC-AUC.
    6. Display an estimated churn probability for entered customer details.

    **Important limitation:** This project uses synthetic educational data. It is
    not validated for real customer decisions. Predictions should not be used as
    the sole basis for denying, changing or prioritising customer services.
    """)
    st.markdown("**Target variable:** `churn_30d` — whether churn occurs within 30 days.")
    st.markdown("**Project tools:** Python, Pandas, NumPy, Scikit-learn, Matplotlib and Streamlit.")

st.divider()
st.caption("Predictive Telecom Customer Churn | Academic demonstration")
