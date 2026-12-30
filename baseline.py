
from pathlib import Path
import csv
import json

BASE = Path(__file__).resolve().parent

def load(name):
    with (BASE / 'data' / name).open(newline='') as f:
        return list(csv.DictReader(f))

rows = load('customers.csv')

train = [r for r in rows if r['split'] == 'train']

# Contract-Based Baseline
base = (sum(int(r['churn_30d']) for r in train) + 1) / (len(train) + 2)

probs = {}

for c in {r['contract'] for r in rows}:
    g = [r for r in train if r['contract'] == c]
    probs[c] = (
        sum(int(r['churn_30d']) for r in g) + 5 * base
    ) / (len(g) + 5)

print("CONTRACT-BASED BASELINE")

for split in ['validation', 'test']:
    g = [r for r in rows if r['split'] == split]

    brier = sum(
        (probs[r['contract']] - int(r['churn_30d'])) ** 2
        for r in g
    ) / len(g)

    print(split, "Brier Score:", brier)

# Constant Base-Rate Baseline
train_churn_rate = sum(
    int(r['churn_30d']) for r in train
) / len(train)

print("\nCONSTANT BASE-RATE BASELINE")
print("Training churn rate:", train_churn_rate)

for split in ['validation', 'test']:
    g = [r for r in rows if r['split'] == split]

    brier = sum(
        (train_churn_rate - int(r['churn_30d'])) ** 2
        for r in g
    ) / len(g)

    print(split, "Brier Score:", brier)

print("\nBaseline comparison completed!")
