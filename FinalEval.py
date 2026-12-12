
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ADVIClassifier import ADVIClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import calibration_curve
from sklearn.metrics import log_loss

# Load data
df = pd.read_csv("data/CDCDiabetesFullBinary.csv")
y = df["Diabetes_binary"].to_numpy()
X = df.drop(columns="Diabetes_binary").to_numpy()

# Same 60/20/20 split used in the ADVI driver
X_trainval, X_test, y_trainval, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
X_train, X_val, y_train, y_val = train_test_split(
    X_trainval, y_trainval, test_size=0.25,
    stratify=y_trainval, random_state=42
)

# Standardize using training data only
scaler = StandardScaler().fit(X_train)
X_train_s = scaler.transform(X_train)
X_val_s = scaler.transform(X_val)

# ADVI needs an explicit bias column
add_bias = lambda X: np.hstack([X, np.ones((len(X), 1))])
X_train_advi = add_bias(X_train_s)
X_val_advi = add_bias(X_val_s)

# Train ADVI
advi = ADVIClassifier(
    X_train_advi, alpha=0.5, sigma=0.1,
    diagonal=True, num_epochs=2000
)
advi.fit(X_train_advi, y_train, lr=0.01, M=10)

pred = advi.predict_proba(X_val_advi, num_samples=500)

p_advi = pred["mean"].cpu().numpy()
p_advi_std = pred["std"].cpu().numpy()

# Train MAP logistic regression
map_model = LogisticRegression(C=100, solver="lbfgs", max_iter=1000)
map_model.fit(X_train_s, y_train)

p_map = map_model.predict_proba(X_val_s)[:, 1]

# Compare log loss
print(f"ADVI validation log loss: {log_loss(y_val, p_advi)}")
print(f"MAP validation log loss:  {log_loss(y_val, p_map)}")

# Calibration curves
frac_advi, mean_advi = calibration_curve(
    y_val, p_advi, n_bins=10, strategy="quantile"
)
frac_map, mean_map = calibration_curve(
    y_val, p_map, n_bins=10, strategy="quantile"
)

plt.figure(figsize=(7, 7))
plt.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
plt.plot(mean_advi, frac_advi, "o-", label="ADVI")
plt.plot(mean_map, frac_map, "s-", label="MAP")

plt.xlabel("Mean predicted probability")
plt.ylabel("Fraction of positives")
plt.title("Validation Calibration Curves")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

diff = np.abs(p_advi - p_map)

print("Mean absolute difference:", diff.mean())
print("Max absolute difference:", diff.max())
print("Correlation:", np.corrcoef(p_advi, p_map)[0, 1])

pred = advi.predict_proba(X_val_advi)

print("Mean predictive uncertainty:", pred["std"].mean().item())
print("Maximum predictive uncertainty:", pred["std"].max().item())
print("Minimum predictive uncertainty:", pred["std"].min().item())
