"""
    ClassifyADVIUpgrade2.py

    Author:      Jordan Gasaatura, Kene Olusanya, Andrew Bacigalupi
    Date:        2026-12-03
    Description: Driver file for diabetes classification using 
                 automatically-differntiated variational inference (ADVI) to 
                 approximate the posterior of Bayesian Logistic Regression 
                 based on CDC Health Indicator Data.
    Upgrade 2:   Using ADVI with a full covariance matrix (allowing 
                 covariance between features). 
"""
from ADVIClassifier import ADVIClassifier
import numpy as np
import torch
from torch.optim import Adam
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score



df = pd.read_csv('data/CDCDiabetesFullBinary.csv')

y_N = np.array(df['Diabetes_binary'])
x_ND = df.drop(columns="Diabetes_binary").to_numpy()
print(y_N.shape)
print(x_ND.shape)

# Train-Test split of data
X_train, X_test, y_train, y_test = train_test_split(
    x_ND, y_N, 
    stratify=y_N,
    test_size=0.2,    # 80% train, 20% test
    random_state=42   # Ensures reproducible results
)

model = ADVIClassifier(X_train, alpha=0.005, sigma=0.5, diagonal=False, num_epochs=1000)
model.fit(X_train, y_train, lr=0.001, M=1)
y_const_pred = np.zeros(len(y_test), dtype=int)

y_pred = model.predict_proba(X_test, num_samples=100)

# our_cm = confusion_matrix(y_test, y_pred)
# print(our_cm)
# print(classification_report(y_test, y_pred, zero_division=0))

# print("CONSTANT")
# constant_cm = confusion_matrix(y_test, y_const_pred)
# print(constant_cm)
# print(classification_report(y_test, y_const_pred, zero_division=0))

train_mean = y_train.mean()
p_const = np.full(len(y_test), train_mean)
p_half = np.full(len(y_test), 0.5)

print(f"Always Predicting 0.5:       logloss={log_loss(y_test, p_half):.4f}")
print(f"Always Predicting Mean Prob:  logloss={log_loss(y_test, p_const):.4f}")
print(f"Our Best Log Reg Model        logloss={log_loss(y_test, y_pred):.4f}")

auprc = average_precision_score(y_test, y_pred)
print(f"AUPRC (Average Precision): {auprc:.4f}")


"""
Always Predicting 0.5:       logloss=0.6931
Always Predicting Mean Prob:  logloss=0.4037
Our Best Log Reg Model        logloss=0.3886
AUPRC (Average Precision): 0.2064
M=1, epochs=1000
"""
