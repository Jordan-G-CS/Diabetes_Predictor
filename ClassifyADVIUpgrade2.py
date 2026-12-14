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

# scaler = StandardScaler()
# X_train = scaler.fit_transform(X_train)
# X_val = scaler.transform(X_val)
# X_test = scaler.transform(X_test)

# 3. Fit the scaler on training rows only, then transform every split
scaler = StandardScaler().fit(X_train)
add_bias = lambda X: np.hstack([X, np.ones((X.shape[0], 1))])

def prep(X):
    return add_bias(scaler.transform(X))   # bias column last

X_train_p = prep(X_train)
X_val_p = prep(X_val)
X_test_p = prep(X_test)


param_grid = {
    # could add 0.05 back in
    "alpha": [0.5],
    # "sigma": [0.5413, -0.4328, -2.2522], # via math of the cholesky factor, initializes diagonal to [1.0, 0.5, 0.1]
    "sigma": [0.5], # via math of the cholesky factor, initializes diagonal to [1.0, 0.5, 0.1]
    "lr": [1e-2],
    "M": [50], 
    "Epochs": [10000]
}

best_score = float("inf")
best_params = None
best_auprc = 0


for alpha, sigma, lr, M, E in itertools.product(
    param_grid["alpha"], param_grid["sigma"], param_grid["lr"], param_grid["M"], param_grid["Epochs"]
):
    model = ADVIClassifier(X_train_p, alpha=alpha, sigma=sigma,
                           diagonal=False, num_epochs=E)
    model.fit(X_train_p, y_train, lr=lr, M=M)

    # p_val = model.predict_proba(X_val_p, num_samples=100).numpy()
    p_val = model.predict_proba(
    X_val_p, num_samples=500
)["mean"].numpy()
    score = log_loss(y_val, p_val)  # lower is better
    auprc = average_precision_score(y_val, p_val)

    if score < best_score:
        best_score = score
        best_auprc = auprc
        best_params = {
            "alpha": alpha,
            "sigma": sigma,
            "lr": lr,
            "M": M,
            "Epochs": E,
        }

        # print only for better scores
        print(
            f"alpha: {alpha:>8} sigma: {sigma:>8} lr: {lr:>8} "
            f"M: {M} Epochs: {E} Score: {score:>12.4f} AUPRC: {auprc:>8.4f}"
            )

print("best:", best_params, f"val logloss={best_score:.4f}, val auprc={best_auprc}")



"""
code for testing
"""

# model = ADVIClassifier(X_train_p, alpha=0.5, sigma=1, diagonal=False, num_epochs=1000)
# model.fit(X_train_p, y_train, lr=0.01, M=10)
# y_const_pred = np.zeros(len(y_test), dtype=int)

# y_pred = model.predict_proba(X_test_p, num_samples=100)["mean"].numpy()



# train_mean = y_train.mean()
# p_const = np.full(len(y_test), train_mean)
# p_half = np.full(len(y_test), 0.5)

# print(f"Always Predicting 0.5:       logloss={log_loss(y_test, p_half):.4f}")
# print(f"Always Predicting Mean Prob:  logloss={log_loss(y_test, p_const):.4f}")
# print(f"Our Best Log Reg Model        logloss={log_loss(y_test, y_pred):.4f}")

# auprc = average_precision_score(y_test, y_pred)
# print(f"AUPRC (Average Precision): {auprc:.4f}")


"""
Always Predicting 0.5:       logloss=0.6931
Always Predicting Mean Prob:  logloss=0.4037
Our Best Log Reg Model        logloss=0.3886
AUPRC (Average Precision): 0.2064
M=1, epochs=1000

best test:
Always Predicting 0.5:       logloss=0.6931
Always Predicting Mean Prob:  logloss=0.4037
Our Best Log Reg Model        logloss=0.3222
AUPRC (Average Precision): 0.3945
"""



"""
best ones so far:
with things scaled
best: {'alpha': 0.5, 'sigma': 1, 'lr': 0.01, 'M': 10, 'Epochs': 1000} val logloss=0.3204, val auprc=0.4026149225871652


best: {'alpha': 0.5, 'sigma': -2.2522, 'lr': 0.01, 'M': 10, 'Epochs': 500} val logloss=0.3428, val auprc=0.3433814126424596
best: {'alpha': 10.0, 'sigma': -0.4328, 'lr': 0.01, 'M': 1, 'Epochs': 2000} val logloss=0.3386, val auprc=0.34613172313710394


alpha:     0.05 sigma:  -2.2522 lr:     0.01 M: 1 Epochs: 2000 Score:       0.3398 AUPRC:   0.3391 iffy cause M=1
alpha:      0.5 sigma:  -2.2522 lr:     0.01 M: 10 Epochs: 2000 Score:       0.3424 AUPRC:   0.3518
alpha:      1.0 sigma:  -0.4328 lr:     0.01 M: 10 Epochs: 2000 Score:       0.3410 AUPRC:   0.3485
alpha:      5.0 sigma:  -2.2522 lr:     0.01 M: 10 Epochs: 1000 Score:       0.3403 AUPRC:   0.3528
alpha:     10.0 sigma:  -0.4328 lr:     0.01 M: 1 Epochs: 2000 Score:       0.3386 AUPRC:   0.3461 iffy cause M=1
"""

"""
an ok run, took too long:
alpha:    0.005 sigma:   0.5413 lr:    0.001 M: 1 Epochs: 100 Score:       0.6263
alpha:    0.005 sigma:   0.5413 lr:    0.001 M: 1 Epochs: 500 Score:       0.4443
alpha:    0.005 sigma:   0.5413 lr:    0.001 M: 1 Epochs: 1000 Score:       0.3956
alpha:    0.005 sigma:   0.5413 lr:    0.001 M: 10 Epochs: 1000 Score:       0.3949
alpha:    0.005 sigma:   0.5413 lr:    0.001 M: 1000 Epochs: 500 Score:       0.3900
alpha:    0.005 sigma:   0.5413 lr:     0.01 M: 10 Epochs: 1000 Score:       0.3742
best is the last one
"""


"""
bad run:
alpha:    0.005 sigma:   0.5413 lr:    0.001 M: 1 Epochs: 100 Score:       0.4084
alpha:    0.005 sigma:   0.5413 lr:    0.001 M: 1 Epochs: 500 Score:       0.4004
alpha:    0.005 sigma:   0.5413 lr:    0.001 M: 1 Epochs: 1000 Score:       0.4017
alpha:    0.005 sigma:   0.5413 lr:    0.001 M: 10 Epochs: 100 Score:       0.4082
alpha:    0.005 sigma:   0.5413 lr:    0.001 M: 10 Epochs: 500 Score:       0.3937
alpha:    0.005 sigma:   0.5413 lr:    0.001 M: 10 Epochs: 1000 Score:       0.4011
alpha:    0.005 sigma:   0.5413 lr:    0.001 M: 100 Epochs: 100 Score:       0.4128
alpha:    0.005 sigma:   0.5413 lr:    0.001 M: 100 Epochs: 500 Score:       0.3953
alpha:    0.005 sigma:   0.5413 lr:    0.001 M: 100 Epochs: 1000 Score:       0.3923
alpha:    0.005 sigma:   0.5413 lr:    0.001 M: 1000 Epochs: 100 Score:       0.3938
alpha:    0.005 sigma:   0.5413 lr:    0.001 M: 1000 Epochs: 500 Score:       0.4056
alpha:    0.005 sigma:   0.5413 lr:    0.001 M: 1000 Epochs: 1000 Score:       0.3987
alpha:    0.005 sigma:   0.5413 lr:     0.01 M: 1 Epochs: 100 Score:       0.3767
alpha:    0.005 sigma:   0.5413 lr:     0.01 M: 1 Epochs: 500 Score:       0.3764
alpha:    0.005 sigma:   0.5413 lr:     0.01 M: 1 Epochs: 1000 Score:       0.3751
alpha:    0.005 sigma:   0.5413 lr:     0.01 M: 10 Epochs: 100 Score:       0.3764
alpha:    0.005 sigma:   0.5413 lr:     0.01 M: 10 Epochs: 500 Score:       0.3748
alpha:    0.005 sigma:   0.5413 lr:     0.01 M: 10 Epochs: 1000 Score:       0.3789
alpha:    0.005 sigma:   0.5413 lr:     0.01 M: 100 Epochs: 100 Score:       0.3773
alpha:    0.005 sigma:   0.5413 lr:     0.01 M: 100 Epochs: 500 Score:       0.3748
alpha:    0.005 sigma:   0.5413 lr:     0.01 M: 100 Epochs: 1000 Score:       0.3769
alpha:    0.005 sigma:   0.5413 lr:     0.01 M: 1000 Epochs: 100 Score:       0.3754
alpha:    0.005 sigma:   0.5413 lr:     0.01 M: 1000 Epochs: 500 Score:       0.3736
alpha:    0.005 sigma:   0.5413 lr:     0.01 M: 1000 Epochs: 1000 Score:       0.3757
alpha:    0.005 sigma:  -0.4328 lr:    0.001 M: 1 Epochs: 100 Score:       0.3952
alpha:    0.005 sigma:  -0.4328 lr:    0.001 M: 1 Epochs: 500 Score:       0.4022
alpha:    0.005 sigma:  -0.4328 lr:    0.001 M: 1 Epochs: 1000 Score:       0.3927
alpha:    0.005 sigma:  -0.4328 lr:    0.001 M: 10 Epochs: 100 Score:       0.3929
alpha:    0.005 sigma:  -0.4328 lr:    0.001 M: 10 Epochs: 500 Score:       0.3947
alpha:    0.005 sigma:  -0.4328 lr:    0.001 M: 10 Epochs: 1000 Score:       0.3904
alpha:    0.005 sigma:  -0.4328 lr:    0.001 M: 100 Epochs: 100 Score:       0.3902
alpha:    0.005 sigma:  -0.4328 lr:    0.001 M: 100 Epochs: 500 Score:       0.3941
alpha:    0.005 sigma:  -0.4328 lr:    0.001 M: 100 Epochs: 1000 Score:       0.3936
alpha:    0.005 sigma:  -0.4328 lr:    0.001 M: 1000 Epochs: 100 Score:       0.3948
alpha:    0.005 sigma:  -0.4328 lr:    0.001 M: 1000 Epochs: 500 Score:       0.3931
alpha:    0.005 sigma:  -0.4328 lr:    0.001 M: 1000 Epochs: 1000 Score:       0.3959
alpha:    0.005 sigma:  -0.4328 lr:     0.01 M: 1 Epochs: 100 Score:       0.3747
alpha:    0.005 sigma:  -0.4328 lr:     0.01 M: 1 Epochs: 500 Score:       0.3735
alpha:    0.005 sigma:  -0.4328 lr:     0.01 M: 1 Epochs: 1000 Score:       0.3745
alpha:    0.005 sigma:  -0.4328 lr:     0.01 M: 10 Epochs: 100 Score:       0.3731
alpha:    0.005 sigma:  -0.4328 lr:     0.01 M: 10 Epochs: 500 Score:       0.3736
alpha:    0.005 sigma:  -0.4328 lr:     0.01 M: 10 Epochs: 1000 Score:       0.3740
alpha:    0.005 sigma:  -0.4328 lr:     0.01 M: 100 Epochs: 100 Score:       0.3742
alpha:    0.005 sigma:  -0.4328 lr:     0.01 M: 100 Epochs: 500 Score:       0.3748
alpha:    0.005 sigma:  -0.4328 lr:     0.01 M: 100 Epochs: 1000 Score:       0.3749
alpha:    0.005 sigma:  -0.4328 lr:     0.01 M: 1000 Epochs: 100 Score:       0.3735
alpha:    0.005 sigma:  -0.4328 lr:     0.01 M: 1000 Epochs: 500 Score:       0.3744
alpha:    0.005 sigma:  -0.4328 lr:     0.01 M: 1000 Epochs: 1000 Score:       0.3739
alpha:    0.005 sigma:  -2.2522 lr:    0.001 M: 1 Epochs: 100 Score:       0.3760
alpha:    0.005 sigma:  -2.2522 lr:    0.001 M: 1 Epochs: 500 Score:       0.3764
alpha:    0.005 sigma:  -2.2522 lr:    0.001 M: 1 Epochs: 1000 Score:       0.3763
alpha:    0.005 sigma:  -2.2522 lr:    0.001 M: 10 Epochs: 100 Score:       0.3757
alpha:    0.005 sigma:  -2.2522 lr:    0.001 M: 10 Epochs: 500 Score:       0.3757
alpha:    0.005 sigma:  -2.2522 lr:    0.001 M: 10 Epochs: 1000 Score:       0.3762
alpha:    0.005 sigma:  -2.2522 lr:    0.001 M: 100 Epochs: 100 Score:       0.3755
alpha:    0.005 sigma:  -2.2522 lr:    0.001 M: 100 Epochs: 500 Score:       0.3757
alpha:    0.005 sigma:  -2.2522 lr:    0.001 M: 100 Epochs: 1000 Score:       0.3756
alpha:    0.005 sigma:  -2.2522 lr:    0.001 M: 1000 Epochs: 100 Score:       0.3760
alpha:    0.005 sigma:  -2.2522 lr:    0.001 M: 1000 Epochs: 500 Score:       0.3776
alpha:    0.005 sigma:  -2.2522 lr:    0.001 M: 1000 Epochs: 1000 Score:       0.3752
alpha:    0.005 sigma:  -2.2522 lr:     0.01 M: 1 Epochs: 100 Score:       0.3728
alpha:    0.005 sigma:  -2.2522 lr:     0.01 M: 1 Epochs: 500 Score:       0.3735
alpha:    0.005 sigma:  -2.2522 lr:     0.01 M: 1 Epochs: 1000 Score:       0.3737
alpha:    0.005 sigma:  -2.2522 lr:     0.01 M: 10 Epochs: 100 Score:       0.3732
alpha:    0.005 sigma:  -2.2522 lr:     0.01 M: 10 Epochs: 500 Score:       0.3731
alpha:    0.005 sigma:  -2.2522 lr:     0.01 M: 10 Epochs: 1000 Score:       0.3731
alpha:    0.005 sigma:  -2.2522 lr:     0.01 M: 100 Epochs: 100 Score:       0.3731
alpha:    0.005 sigma:  -2.2522 lr:     0.01 M: 100 Epochs: 500 Score:       0.3729
alpha:    0.005 sigma:  -2.2522 lr:     0.01 M: 100 Epochs: 1000 Score:       0.3733
alpha:    0.005 sigma:  -2.2522 lr:     0.01 M: 1000 Epochs: 100 Score:       0.3733
alpha:    0.005 sigma:  -2.2522 lr:     0.01 M: 1000 Epochs: 500 Score:       0.3730
alpha:    0.005 sigma:  -2.2522 lr:     0.01 M: 1000 Epochs: 1000 Score:       0.3739
alpha:     0.05 sigma:   0.5413 lr:    0.001 M: 1 Epochs: 100 Score:       0.4004
alpha:     0.05 sigma:   0.5413 lr:    0.001 M: 1 Epochs: 500 Score:       0.4001
alpha:     0.05 sigma:   0.5413 lr:    0.001 M: 1 Epochs: 1000 Score:       0.4000
alpha:     0.05 sigma:   0.5413 lr:    0.001 M: 10 Epochs: 100 Score:       0.4060
alpha:     0.05 sigma:   0.5413 lr:    0.001 M: 10 Epochs: 500 Score:       0.4119
alpha:     0.05 sigma:   0.5413 lr:    0.001 M: 10 Epochs: 1000 Score:       0.3902
alpha:     0.05 sigma:   0.5413 lr:    0.001 M: 100 Epochs: 100 Score:       0.4044
alpha:     0.05 sigma:   0.5413 lr:    0.001 M: 100 Epochs: 500 Score:       0.3897
alpha:     0.05 sigma:   0.5413 lr:    0.001 M: 100 Epochs: 1000 Score:       0.3917
"""