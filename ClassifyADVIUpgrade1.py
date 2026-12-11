"""
    ClassifyADVIUpgrade1.py

    Author:      Jordan Gasaatura, Kene Olusanya, Andrew Bacigalupi
    Date:        2026-12-03
    Description: Driver file for diabetes classification using 
                 automatically-differntiated variational inference (ADVI)  
                 approximate the posterior of Bayesian Logistic Regression 
                 based on CDC Health Indicator Data. 
    Upgrade 1:   Using ADVI with a diagonal covariance matrix 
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
import itertools


df = pd.read_csv('data/CDCDiabetesFullBinary.csv')

y_N = np.array(df['Diabetes_binary'])
x_ND = df.drop(columns="Diabetes_binary").to_numpy()
cols = ["GenHlth", "HighBP", "DiffWalk", "BMI", "HighChol", "Age", "HeartDiseaseorAttack", "PhysHlth"]
subset = df[cols]

print(y_N.shape)
print(x_ND.shape)

# 1. Hold out the test set (20%)
X_trainval, X_test, y_trainval, y_test = train_test_split(
    x_ND, y_N,
    stratify=y_N,
    test_size=0.2,
    random_state=42
)

# 2. Split the remainder into train and validation.
#    0.25 of 80% = 20% of the total, giving 60/20/20 overall.
X_train, X_val, y_train, y_val = train_test_split(
    X_trainval, y_trainval,
    stratify=y_trainval,
    test_size=0.25,
    random_state=42
)

# X_train = X_train.to_numpy()
# X_test = X_test.to_numpy()

param_grid = {
    "alpha": [0.5, 1.0, 5.0, 10.0],
    "sigma": [0.1],
    "lr": [1e-2],
    "M": [1, 10, 100], 
    "Epochs": [100, 500]
}

best_score = float("inf")
best_params = None
results = []
best_auprc = 0

# for alpha, sigma, lr, M, E in itertools.product(
#     param_grid["alpha"], param_grid["sigma"], param_grid["lr"], param_grid["M"], param_grid["Epochs"]
# ):
#     model = ADVIClassifier(X_train, alpha=alpha, sigma=sigma,
#                            diagonal=True, num_epochs=E)
#     model.fit(X_train, y_train, lr=lr, M=M)

#     p_val = model.predict_proba(X_val, num_samples=100).numpy()
#     score = log_loss(y_val, p_val)  # lower is better
#     auprc = average_precision_score(y_val, p_val)
#     results.append({"alpha": alpha, "sigma": sigma, "lr": lr, "val_logloss": score, "val_auprc": auprc})

#     print(f"alpha: {alpha:>8} sigma: {sigma:>8} lr: {lr:>8} Epochs: {E} M samples: {M} Log Loss: {score:>12.4f}, AUPRC: {auprc}")
#     if score < best_score:
#         best_score = score
#         best_auprc = auprc
#         best_params = {"alpha": alpha, "sigma": sigma, "lr": lr}

# print("best:", best_params, f"val logloss={best_score:.4f}, val auprc={best_auprc}")



model = ADVIClassifier(X_test, alpha=5.0, sigma=0.1, diagonal=True, num_epochs=500)
model.fit(X_test, y_test, lr=0.01, M=10)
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

""" M = 100, E = 1000
Always Predicting 0.5:       logloss=0.6931
Always Predicting Mean Prob:  logloss=0.4037
Our Best Log Reg Model        logloss=0.3821
AUPRC (Average Precision): 0.2468
"""

# alpha:    0.005 sigma:      0.1 lr:    0.001 Score:       0.3944
# alpha:    0.005 sigma:      0.1 lr:     0.01 Score:       0.3673
# alpha:    0.005 sigma:      0.5 lr:    0.001 Score:       0.3970
# alpha:    0.005 sigma:      0.5 lr:     0.01 Score:       0.3726
# alpha:    0.005 sigma:      1.0 lr:    0.001 Score:       0.3949
# alpha:    0.005 sigma:      1.0 lr:     0.01 Score:       0.3699
# alpha:     0.05 sigma:      0.1 lr:    0.001 Score:       0.3851
# alpha:     0.05 sigma:      0.1 lr:     0.01 Score:       0.3405
# alpha:     0.05 sigma:      0.5 lr:    0.001 Score:       0.4052
# alpha:     0.05 sigma:      0.5 lr:     0.01 Score:       0.3417
# alpha:     0.05 sigma:      1.0 lr:    0.001 Score:       0.3914
# alpha:     0.05 sigma:      1.0 lr:     0.01 Score:       0.3426
# alpha:      0.5 sigma:      0.1 lr:    0.001 Score:       0.3991
# alpha:      0.5 sigma:      0.1 lr:     0.01 Score:       0.3398
# alpha:      0.5 sigma:      0.5 lr:    0.001 Score:       0.3882
# alpha:      0.5 sigma:      0.5 lr:     0.01 Score:       0.3455
# alpha:      0.5 sigma:      1.0 lr:    0.001 Score:       0.3959
# alpha:      0.5 sigma:      1.0 lr:     0.01 Score:       0.3412
# best: {'alpha': 0.5, 'sigma': 0.1, 'lr': 0.01} val logloss=0.3398

"""
alpha:      0.5 sigma:      0.1 lr:     0.01 Epochs: 100 M samples: 1 Log Loss:       0.4025, AUPRC: 0.23529825947803834
alpha:      0.5 sigma:      0.1 lr:     0.01 Epochs: 500 M samples: 1 Log Loss:       0.3814, AUPRC: 0.3166834307284514
alpha:      0.5 sigma:      0.1 lr:     0.01 Epochs: 100 M samples: 10 Log Loss:       0.3844, AUPRC: 0.2562070231632419
alpha:      0.5 sigma:      0.1 lr:     0.01 Epochs: 500 M samples: 10 Log Loss:       0.3399, AUPRC: 0.34471617169872115
alpha:      0.5 sigma:      0.1 lr:     0.01 Epochs: 100 M samples: 100 Log Loss:       0.3786, AUPRC: 0.2648309427705496
alpha:      0.5 sigma:      0.1 lr:     0.01 Epochs: 500 M samples: 100 Log Loss:       0.3426, AUPRC: 0.3472051752076232
alpha:      1.0 sigma:      0.1 lr:     0.01 Epochs: 100 M samples: 1 Log Loss:       0.3882, AUPRC: 0.23679225377471447
alpha:      1.0 sigma:      0.1 lr:     0.01 Epochs: 500 M samples: 1 Log Loss:       0.3566, AUPRC: 0.3185492004968195
alpha:      1.0 sigma:      0.1 lr:     0.01 Epochs: 100 M samples: 10 Log Loss:       0.3936, AUPRC: 0.26296909891158243
alpha:      1.0 sigma:      0.1 lr:     0.01 Epochs: 500 M samples: 10 Log Loss:       0.3434, AUPRC: 0.3393462436358737
alpha:      1.0 sigma:      0.1 lr:     0.01 Epochs: 100 M samples: 100 Log Loss:       0.3781, AUPRC: 0.2575941050051828
alpha:      1.0 sigma:      0.1 lr:     0.01 Epochs: 500 M samples: 100 Log Loss:       0.3406, AUPRC: 0.34711904547838635
alpha:      5.0 sigma:      0.1 lr:     0.01 Epochs: 100 M samples: 1 Log Loss:       0.3917, AUPRC: 0.21499082093563363
alpha:      5.0 sigma:      0.1 lr:     0.01 Epochs: 500 M samples: 1 Log Loss:       0.3469, AUPRC: 0.3260168739935758
alpha:      5.0 sigma:      0.1 lr:     0.01 Epochs: 100 M samples: 10 Log Loss:       0.3835, AUPRC: 0.26011439940801706
alpha:      5.0 sigma:      0.1 lr:     0.01 Epochs: 500 M samples: 10 Log Loss:       0.3424, AUPRC: 0.3408529358119343
alpha:      5.0 sigma:      0.1 lr:     0.01 Epochs: 100 M samples: 100 Log Loss:       0.3697, AUPRC: 0.2744302209458111
alpha:      5.0 sigma:      0.1 lr:     0.01 Epochs: 500 M samples: 100 Log Loss:       0.3399, AUPRC: 0.3475981833020923
alpha:     10.0 sigma:      0.1 lr:     0.01 Epochs: 100 M samples: 1 Log Loss:       0.3937, AUPRC: 0.21610639063923545
alpha:     10.0 sigma:      0.1 lr:     0.01 Epochs: 500 M samples: 1 Log Loss:       0.3502, AUPRC: 0.3300582829776456
alpha:     10.0 sigma:      0.1 lr:     0.01 Epochs: 100 M samples: 10 Log Loss:       0.3831, AUPRC: 0.2599764786264515
alpha:     10.0 sigma:      0.1 lr:     0.01 Epochs: 500 M samples: 10 Log Loss:       0.3457, AUPRC: 0.3408421772105649
alpha:     10.0 sigma:      0.1 lr:     0.01 Epochs: 100 M samples: 100 Log Loss:       0.3765, AUPRC: 0.26732147552949054
alpha:     10.0 sigma:      0.1 lr:     0.01 Epochs: 500 M samples: 100 Log Loss:       0.3414, AUPRC: 0.3484614364185854
best: {'alpha': 5.0, 'sigma': 0.1, 'lr': 0.01} val logloss=0.3399, val auprc=0.3475981833020923
"""