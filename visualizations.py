import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

# 1. Churn Distribution
df = pd.read_csv("data/customers.csv")

df["churn_30d"].value_counts().sort_index().plot(
    kind="bar",
    rot=0
)

plt.title("Customer Churn Distribution")
plt.xlabel("Churn (0 = No, 1 = Yes)")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.savefig("churn_distribution.png")
plt.close()


# 2. Model Comparison
models = [
    "Contract Baseline",
    "Constant Baseline",
    "Logistic Regression"
]

brier_scores = [0.0955, 0.1140, 0.2124]

plt.bar(models, brier_scores)
plt.title("Model Comparison - Brier Score")
plt.ylabel("Brier Score")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig("model_comparison.png")
plt.close()


# 3. Feature Importance
importance = pd.read_csv("feature_importance.csv")
importance = importance.sort_values("Importance")

plt.barh(importance["Feature"], importance["Importance"])
plt.title("Feature Importance")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("feature_importance.png")
plt.close()


# 4. Confusion Matrix
results = pd.read_csv("error_analysis.csv")

ConfusionMatrixDisplay.from_predictions(
    results["Actual"],
    results["Predicted"]
)

plt.title("Customer Churn Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.close()

print("All four visualisations created successfully!")