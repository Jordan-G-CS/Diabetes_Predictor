
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ADVIClassifier import ADVIClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data/CDCDiabetesFullBinary.csv")
y = df["Diabetes_binary"].to_numpy()
X = df.drop(columns="Diabetes_binary").to_numpy()

X_trainval, X_test, y_trainval, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
X_train, X_val, y_train, y_val = train_test_split(
    X_trainval, y_trainval, test_size=0.25,
    stratify=y_trainval, random_state=42
)

fractions = [0.05, 0.10, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
rng = np.random.default_rng(42)
uncertainties, min_stds, max_stds = [], [], []

# Create nested, stratified training subsets
class_indices = {
    c: rng.permutation(np.flatnonzero(y_train == c))
    for c in np.unique(y_train)
}

for fraction in fractions:
    idx = np.concatenate([
        indices[:round(fraction * len(indices))]
        for indices in class_indices.values()
    ])

    scaler = StandardScaler().fit(X_train[idx])
    X_sub = scaler.transform(X_train[idx])
    X_val_s = scaler.transform(X_val)

    X_sub = np.hstack([X_sub, np.ones((len(X_sub), 1))])
    X_val_p = np.hstack([X_val_s, np.ones((len(X_val_s), 1))])

    model = ADVIClassifier(
        X_sub, alpha=0.5, sigma=0.1,
        diagonal=False, num_epochs=1000
    )
    model.fit(X_sub, y_train[idx], lr=0.01, M=10)

    pred = model.predict_proba(X_val_p, num_samples=1000)
    uncertainty = pred["std"].mean().item()
    max_std = pred["std"].max().item()
    min_std = pred["std"].min().item()
    min_stds.append(min_std)
    max_stds.append(max_std)
    uncertainties.append(uncertainty)

    print(f"{fraction:.0%} data: mean uncertainty = {uncertainty:.5f}")
    print(f"{fraction:.0%} data: min std = {min_std:.5f}")
    print(f"{fraction:.0%} data: max std = {max_std:.5f}")

plt.plot(np.array(fractions) * 100, uncertainties, "o-", color="black")
plt.plot(np.array(fractions) * 100, min_stds, "o-", color="blue")
plt.plot(np.array(fractions) * 100, max_stds, "o-", color="red")
plt.xlabel("Training data used (%)")
plt.ylabel("Mean predictive standard deviation")
plt.title("ADVI Uncertainty vs. Training Set Size")
plt.grid(alpha=0.3)
plt.show()
