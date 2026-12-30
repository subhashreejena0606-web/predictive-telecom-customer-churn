# Predictive Telecom Customer Churn Analysis

## 1. Project Overview
This project develops a machine learning-based system to predict telecom customer churn within the next 30 days.

The objective is to identify customers who are likely to discontinue their telecom services and help businesses understand potential churn patterns.

## 2. Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- VS Code

## 3. Machine Learning Models
The project compares:
- Contract-Based Baseline
- Constant Base-Rate Baseline
- Logistic Regression
- Random Forest
- Gradient Boosting

## 4. Dataset
The project uses a synthetic telecom customer dataset containing 320 customer records.

Important features include:
- Customer tenure
- Contract type
- Internet service
- Monthly charges
- Total charges
- Failed payments
- Additional services

Target variable: `churn_30d`

## 5. Model Performance

Logistic Regression test results:

| Metric | Score |
|---|---:|
| ROC-AUC | 0.8304 |
| PR-AUC | 0.5729 |
| Precision | 21.43% |
| Recall | 75% |
| F1 Score | 0.3333 |
| Brier Score | 0.2124 |

Baseline Brier Scores:

| Model | Test Brier Score |
|---|---:|
| Contract-Based Baseline | 0.0955 |
| Constant Base-Rate Baseline | 0.1140 |

## 6. Project Visualisations
The project generates:
- Customer churn distribution
- Model comparison
- Feature importance
- Confusion matrix

## 7. Error Analysis
Test dataset results:
- Correct predictions: 40
- False positives: 22
- False negatives: 2

## 8. How to Run

Install dependencies:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

Run the model:

```bash
py -3.11 train_models.py
```

Generate visualisations:

```bash
py -3.11 visualizations.py
```

## 9. Conclusion
This project demonstrates how machine learning can support telecom customer churn prediction.

The results show that Logistic Regression achieved an ROC-AUC of approximately 0.83, while the simpler contract-based baseline achieved better Brier-score calibration.

The project also demonstrates the importance of model evaluation, feature importance and error analysis.

## 10. Disclaimer
This project uses synthetic educational data. Results should not be interpreted as real-world telecom business performance.