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
import math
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
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve



df = pd.read_csv('data/CDCDiabetesFullBinary.csv')

x_ND = df.drop(columns="Diabetes_binary").to_numpy()
y_N = np.array(df['Diabetes_binary'])


# 1. Split off the test set (20%) first
X_trainval, X_test, y_trainval, y_test = train_test_split(
    x_ND, y_N,
    stratify=y_N,
    test_size=0.2,
    random_state=42
)

# 2. Split the rest into train and validation (60/20 of total)
X_train, X_val, y_train, y_val = train_test_split(
    X_trainval, y_trainval,
    stratify=y_trainval,
    test_size=0.25,
    random_state=42
)

# 3. Fit the scaler on training rows only, then transform every split
scaler = StandardScaler().fit(X_train)
add_bias = lambda X: np.hstack([X, np.ones((X.shape[0], 1))])

def prep(X):
    return add_bias(scaler.transform(X))   # bias column last

X_train_p = prep(X_train)
X_val_p = prep(X_val)
X_test_p = prep(X_test)

# 4. Perform grid search over hyperparameters
param_grid = {
    "alpha": [0.1, 0.5, 1.0],
    "sigma": [0.5],
    "lr": [1e-2],
    "M": [50], 
    "Epochs": [1000]
}

best_score = float("inf")
best_params = None
results = []
best_auprc = 0

for alpha, sigma, lr, M, E in itertools.product(
    param_grid["alpha"], param_grid["sigma"], param_grid["lr"], param_grid["M"], param_grid["Epochs"]):

    model = ADVIClassifier(X_train_p, alpha=alpha, sigma=sigma,
                           diagonal=True, num_epochs=E)
    model.fit(X_train_p, y_train, lr=lr, M=M)

    # p_val = model.predict_proba(X_val_p, num_samples=1000).numpy()
    p_val = model.predict_proba(
    X_val_p, num_samples=500
    )["mean"].numpy()

    score = log_loss(y_val, p_val)  # lower is better
    auprc = average_precision_score(y_val, p_val)
    results.append({"alpha": alpha, "sigma": sigma, "lr": lr, "val_logloss": score, "val_auprc": auprc})

    with torch.no_grad():
        bias_mean =  1 / (1 + math.exp(-1 * model.mu[-1].item()))
        print("LEARNED BIAS: ", bias_mean)

    print(f"alpha: {alpha:>8} sigma: {sigma:>8} lr: {lr:>8} Epochs: {E} M samples: {M} Log Loss: {score:>12.4f}, AUPRC: {auprc}")
    if score < best_score:
        best_score = score
        best_auprc = auprc
        best_params = {"alpha": alpha, "sigma": sigma, "lr": lr, "Epochs": E, "M Samples": M}

print("best:", best_params, f"val logloss={best_score:.4f}, val auprc={best_auprc}")



# 5. train the best model on the combined training and validation set, then evaluate on the test set
model = ADVIClassifier(X_train_p, alpha=5.0, sigma=0.1, diagonal=True, num_epochs=1000)
model.fit(X_train_p, y_train, lr=0.01, M=10)
y_const_pred = np.zeros(len(y_test), dtype=int)

y_pred = model.predict_proba(X_test_p, num_samples=500)["mean"].numpy()

our_cm = confusion_matrix(y_test, y_pred)
print(our_cm)
print(classification_report(y_test, y_pred, zero_division=0))

print("CONSTANT")
constant_cm = confusion_matrix(y_test, y_const_pred)
print(constant_cm)
print(classification_report(y_test, y_const_pred, zero_division=0))



# 6. Evaluate the model using log loss and AUPRC
train_mean = y_train.mean()
p_const = np.full(len(y_test), train_mean)
p_half = np.full(len(y_test), 0.5)



# 7. Print log loss and AUPRC for the constant, mean, and our model
print(f"Always Predicting 0.5:        logloss={log_loss(y_test, p_half):.4f}")
print(f"Always Predicting Mean Prob:  logloss={log_loss(y_test, p_const):.4f}")
print(f"Our Best ADVI Logistic Regression Model        logloss={log_loss(y_test, y_pred):.4f}")

auprc = average_precision_score(y_test, y_pred)
print(f"AUPRC (Average Precision): {auprc:.4f}")

""" M = 100, E = 1000
Always Predicting 0.5:       logloss=0.6931
Always Predicting Mean Prob:  logloss=0.4037
Our Best ADVI Logistic Regression Model        logloss=0.3821
AUPRC (Average Precision): 0.2468
"""


# Below are results from previous experiments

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

""" WITH BIAS AND SCALING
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


"""
alpha:      0.5 sigma:      0.1 lr:     0.01 Epochs: 100 M samples: 1 Log Loss:       0.3912, AUPRC: 0.2868274140216017
alpha:      0.5 sigma:      0.1 lr:     0.01 Epochs: 500 M samples: 1 Log Loss:       0.3456, AUPRC: 0.3429533498353537
alpha:      0.5 sigma:      0.1 lr:     0.01 Epochs: 100 M samples: 10 Log Loss:       0.3553, AUPRC: 0.31788627429522065
alpha:      0.5 sigma:      0.1 lr:     0.01 Epochs: 500 M samples: 10 Log Loss:       0.3435, AUPRC: 0.3483894333115816
alpha:      0.5 sigma:      0.1 lr:     0.01 Epochs: 100 M samples: 100 Log Loss:       0.3517, AUPRC: 0.32364281487784646
alpha:      0.5 sigma:      0.1 lr:     0.01 Epochs: 500 M samples: 100 Log Loss:       0.3426, AUPRC: 0.34971903971835994
alpha:      1.0 sigma:      0.1 lr:     0.01 Epochs: 100 M samples: 1 Log Loss:       0.3726, AUPRC: 0.2751458185126456
alpha:      1.0 sigma:      0.1 lr:     0.01 Epochs: 500 M samples: 1 Log Loss:       0.3458, AUPRC: 0.3388291468580158
alpha:      1.0 sigma:      0.1 lr:     0.01 Epochs: 100 M samples: 10 Log Loss:       0.3560, AUPRC: 0.31269743709540065
alpha:      1.0 sigma:      0.1 lr:     0.01 Epochs: 500 M samples: 10 Log Loss:       0.3430, AUPRC: 0.34827447238551834
alpha:      1.0 sigma:      0.1 lr:     0.01 Epochs: 100 M samples: 100 Log Loss:       0.3518, AUPRC: 0.32013226270224
alpha:      1.0 sigma:      0.1 lr:     0.01 Epochs: 500 M samples: 100 Log Loss:       0.3432, AUPRC: 0.3462698062179439
alpha:      5.0 sigma:      0.1 lr:     0.01 Epochs: 100 M samples: 1 Log Loss:       0.3680, AUPRC: 0.28545005951314617
alpha:      5.0 sigma:      0.1 lr:     0.01 Epochs: 500 M samples: 1 Log Loss:       0.3707, AUPRC: 0.32171408661438794
alpha:      5.0 sigma:      0.1 lr:     0.01 Epochs: 100 M samples: 10 Log Loss:       0.3749, AUPRC: 0.32308342116445016
alpha:      5.0 sigma:      0.1 lr:     0.01 Epochs: 500 M samples: 10 Log Loss:       0.3501, AUPRC: 0.339183431037406
alpha:      5.0 sigma:      0.1 lr:     0.01 Epochs: 100 M samples: 100 Log Loss:       0.3508, AUPRC: 0.3215311279836779
alpha:      5.0 sigma:      0.1 lr:     0.01 Epochs: 500 M samples: 100 Log Loss:       0.3427, AUPRC: 0.34938249578669067
alpha:     10.0 sigma:      0.1 lr:     0.01 Epochs: 100 M samples: 1 Log Loss:       0.3688, AUPRC: 0.292835533003228
alpha:     10.0 sigma:      0.1 lr:     0.01 Epochs: 500 M samples: 1 Log Loss:       0.3452, AUPRC: 0.3390652242517798
alpha:     10.0 sigma:      0.1 lr:     0.01 Epochs: 100 M samples: 10 Log Loss:       0.3596, AUPRC: 0.3124053133181162
alpha:     10.0 sigma:      0.1 lr:     0.01 Epochs: 500 M samples: 10 Log Loss:       0.3446, AUPRC: 0.3528306274294136
alpha:     10.0 sigma:      0.1 lr:     0.01 Epochs: 100 M samples: 100 Log Loss:       0.3502, AUPRC: 0.3230764256286294
alpha:     10.0 sigma:      0.1 lr:     0.01 Epochs: 500 M samples: 100 Log Loss:       0.3433, AUPRC: 0.3519194030946225
best: {'alpha': 0.5, 'sigma': 0.1, 'lr': 0.01} val logloss=0.3426, val auprc=0.34971903971835994
Always Predicting 0.5:       logloss=0.6931
Always Predicting Mean Prob:  logloss=0.4037
Our Best Log Reg Model        logloss=0.3452
AUPRC (Average Precision): 0.3429
"""

""" WITH STANDARD SCALING and a bias term
alpha:      0.5 sigma:      0.1 lr:     0.01 Epochs: 100 M samples: 1 Log Loss:       0.3684, AUPRC: 0.28475818520047635
alpha:      0.5 sigma:      0.1 lr:     0.01 Epochs: 500 M samples: 1 Log Loss:       0.3630, AUPRC: 0.3303617100302015
alpha:      0.5 sigma:      0.1 lr:     0.01 Epochs: 100 M samples: 10 Log Loss:       0.3575, AUPRC: 0.31159917491035866
alpha:      0.5 sigma:      0.1 lr:     0.01 Epochs: 500 M samples: 10 Log Loss:       0.3437, AUPRC: 0.34663811959373997
alpha:      0.5 sigma:      0.1 lr:     0.01 Epochs: 100 M samples: 100 Log Loss:       0.3517, AUPRC: 0.3231867182041443
alpha:      0.5 sigma:      0.1 lr:     0.01 Epochs: 500 M samples: 100 Log Loss:       0.3429, AUPRC: 0.34829892183698996
alpha:      1.0 sigma:      0.1 lr:     0.01 Epochs: 100 M samples: 1 Log Loss:       0.3728, AUPRC: 0.2864292116433019
alpha:      1.0 sigma:      0.1 lr:     0.01 Epochs: 500 M samples: 1 Log Loss:       0.3473, AUPRC: 0.3365709477993542
alpha:      1.0 sigma:      0.1 lr:     0.01 Epochs: 100 M samples: 10 Log Loss:       0.3587, AUPRC: 0.3118197347814709
alpha:      1.0 sigma:      0.1 lr:     0.01 Epochs: 500 M samples: 10 Log Loss:       0.3440, AUPRC: 0.3524045828933437
alpha:      1.0 sigma:      0.1 lr:     0.01 Epochs: 100 M samples: 100 Log Loss:       0.3506, AUPRC: 0.32561419646969064
alpha:      1.0 sigma:      0.1 lr:     0.01 Epochs: 500 M samples: 100 Log Loss:       0.3426, AUPRC: 0.3507620195065869
alpha:      5.0 sigma:      0.1 lr:     0.01 Epochs: 100 M samples: 1 Log Loss:       0.3729, AUPRC: 0.28217204782930905
alpha:      5.0 sigma:      0.1 lr:     0.01 Epochs: 500 M samples: 1 Log Loss:       0.3535, AUPRC: 0.3458051697054917
alpha:      5.0 sigma:      0.1 lr:     0.01 Epochs: 100 M samples: 10 Log Loss:       0.3931, AUPRC: 0.3242478224811351
alpha:      5.0 sigma:      0.1 lr:     0.01 Epochs: 500 M samples: 10 Log Loss:       0.3431, AUPRC: 0.34857486297079526
alpha:      5.0 sigma:      0.1 lr:     0.01 Epochs: 100 M samples: 100 Log Loss:       0.3520, AUPRC: 0.3186234117078164
alpha:      5.0 sigma:      0.1 lr:     0.01 Epochs: 500 M samples: 100 Log Loss:       0.3430, AUPRC: 0.35141351561179085
alpha:     10.0 sigma:      0.1 lr:     0.01 Epochs: 100 M samples: 1 Log Loss:       0.3717, AUPRC: 0.2722957483759066
alpha:     10.0 sigma:      0.1 lr:     0.01 Epochs: 500 M samples: 1 Log Loss:       0.3602, AUPRC: 0.3467229720354258
alpha:     10.0 sigma:      0.1 lr:     0.01 Epochs: 100 M samples: 10 Log Loss:       0.3551, AUPRC: 0.3261193248267087
alpha:     10.0 sigma:      0.1 lr:     0.01 Epochs: 500 M samples: 10 Log Loss:       0.3458, AUPRC: 0.34575593372611285
alpha:     10.0 sigma:      0.1 lr:     0.01 Epochs: 100 M samples: 100 Log Loss:       0.3567, AUPRC: 0.3248033564283257
alpha:     10.0 sigma:      0.1 lr:     0.01 Epochs: 500 M samples: 100 Log Loss:       0.3427, AUPRC: 0.3498637104623916
best: {'alpha': 1.0, 'sigma': 0.1, 'lr': 0.01} val logloss=0.3426, val auprc=0.3507620195065869
"""

""" WITh Scaling and Bias term, search over large epoch values

alpha:      0.5 sigma:      0.1 lr:     0.01 Epochs: 2000 M samples: 1 Log Loss:       0.3437, AUPRC: 0.35085831740284407
alpha:      0.5 sigma:      0.1 lr:     0.01 Epochs: 4000 M samples: 1 Log Loss:       0.3433, AUPRC: 0.3457601397701185
alpha:      0.5 sigma:      0.1 lr:     0.01 Epochs: 2000 M samples: 10 Log Loss:       0.3430, AUPRC: 0.3506724957611883
alpha:      0.5 sigma:      0.1 lr:     0.01 Epochs: 4000 M samples: 10 Log Loss:       0.3433, AUPRC: 0.3456576027886533
alpha:      0.5 sigma:      0.1 lr:     0.01 Epochs: 2000 M samples: 100 Log Loss:       0.3427, AUPRC: 0.3479571702319736
alpha:      0.5 sigma:      0.1 lr:     0.01 Epochs: 4000 M samples: 100 Log Loss:       0.3429, AUPRC: 0.34773736196929295
alpha:      1.0 sigma:      0.1 lr:     0.01 Epochs: 2000 M samples: 1 Log Loss:       0.3467, AUPRC: 0.35600889754865217
alpha:      1.0 sigma:      0.1 lr:     0.01 Epochs: 4000 M samples: 1 Log Loss:       0.3436, AUPRC: 0.34499311444588154
alpha:      1.0 sigma:      0.1 lr:     0.01 Epochs: 2000 M samples: 10 Log Loss:       0.3427, AUPRC: 0.34920776123041714
alpha:      1.0 sigma:      0.1 lr:     0.01 Epochs: 4000 M samples: 10 Log Loss:       0.3429, AUPRC: 0.34750726433044543
alpha:      1.0 sigma:      0.1 lr:     0.01 Epochs: 2000 M samples: 100 Log Loss:       0.3428, AUPRC: 0.3476904326657023
alpha:      1.0 sigma:      0.1 lr:     0.01 Epochs: 4000 M samples: 100 Log Loss:       0.3429, AUPRC: 0.3478443777118151
best: {'alpha': 0.5, 'sigma': 0.1, 'lr': 0.01} val logloss=0.3427, val auprc=0.3479571702319736

"""

"""
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.2991661848032882
alpha:      0.1 sigma:      0.1 lr:    0.001 Epochs: 1000 M samples: 1 Log Loss:       0.4310, AUPRC: 0.3974895583702258
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.19033194052791547
alpha:      0.1 sigma:      0.1 lr:    0.001 Epochs: 2000 M samples: 1 Log Loss:       0.3547, AUPRC: 0.40191994826425564
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.10354922834238335
alpha:      0.1 sigma:      0.1 lr:    0.001 Epochs: 4000 M samples: 1 Log Loss:       0.3224, AUPRC: 0.4027383527983508
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.2987897219776688
alpha:      0.1 sigma:      0.1 lr:    0.001 Epochs: 1000 M samples: 10 Log Loss:       0.4279, AUPRC: 0.3995704671737298
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.18972347272764634
alpha:      0.1 sigma:      0.1 lr:    0.001 Epochs: 2000 M samples: 10 Log Loss:       0.3538, AUPRC: 0.40177033457122446
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.10320311553266615
alpha:      0.1 sigma:      0.1 lr:    0.001 Epochs: 4000 M samples: 10 Log Loss:       0.3223, AUPRC: 0.40267568812056637
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.29875883998848796
alpha:      0.1 sigma:      0.1 lr:    0.001 Epochs: 1000 M samples: 100 Log Loss:       0.4305, AUPRC: 0.39906889344960533
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.18965899241129006
alpha:      0.1 sigma:      0.1 lr:    0.001 Epochs: 2000 M samples: 100 Log Loss:       0.3540, AUPRC: 0.40159306535263545
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.10324365813532173
alpha:      0.1 sigma:      0.1 lr:    0.001 Epochs: 4000 M samples: 100 Log Loss:       0.3223, AUPRC: 0.4026056382405293
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08317267104107398
alpha:      0.1 sigma:      0.1 lr:     0.01 Epochs: 1000 M samples: 1 Log Loss:       0.3208, AUPRC: 0.40234659783428417
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08190642958969804
alpha:      0.1 sigma:      0.1 lr:     0.01 Epochs: 2000 M samples: 1 Log Loss:       0.3208, AUPRC: 0.40223532485622404
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.0821048481881508
alpha:      0.1 sigma:      0.1 lr:     0.01 Epochs: 4000 M samples: 1 Log Loss:       0.3207, AUPRC: 0.40265620227153603
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08280921957520662
alpha:      0.1 sigma:      0.1 lr:     0.01 Epochs: 1000 M samples: 10 Log Loss:       0.3208, AUPRC: 0.4024336023019534
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08209478661777173
alpha:      0.1 sigma:      0.1 lr:     0.01 Epochs: 2000 M samples: 10 Log Loss:       0.3208, AUPRC: 0.40247708242538055
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08211642038219603
alpha:      0.1 sigma:      0.1 lr:     0.01 Epochs: 4000 M samples: 10 Log Loss:       0.3208, AUPRC: 0.40227933392305715
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08296370593190863
alpha:      0.1 sigma:      0.1 lr:     0.01 Epochs: 1000 M samples: 100 Log Loss:       0.3208, AUPRC: 0.4024903436606646
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.0821336736147856
alpha:      0.1 sigma:      0.1 lr:     0.01 Epochs: 2000 M samples: 100 Log Loss:       0.3207, AUPRC: 0.4023274189460379
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08217282912552416
alpha:      0.1 sigma:      0.1 lr:     0.01 Epochs: 4000 M samples: 100 Log Loss:       0.3207, AUPRC: 0.4024772302451349
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.2968558034926499
alpha:      0.1 sigma:      0.3 lr:    0.001 Epochs: 1000 M samples: 1 Log Loss:       0.4454, AUPRC: 0.3948118912326427
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.1853923075552301
alpha:      0.1 sigma:      0.3 lr:    0.001 Epochs: 2000 M samples: 1 Log Loss:       0.3602, AUPRC: 0.39836296452986414
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.10196143034374858
alpha:      0.1 sigma:      0.3 lr:    0.001 Epochs: 4000 M samples: 1 Log Loss:       0.3234, AUPRC: 0.402051556609247
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.296421246879116
alpha:      0.1 sigma:      0.3 lr:    0.001 Epochs: 1000 M samples: 10 Log Loss:       0.4456, AUPRC: 0.3982339331147843
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.18635593110924287
alpha:      0.1 sigma:      0.3 lr:    0.001 Epochs: 2000 M samples: 10 Log Loss:       0.3560, AUPRC: 0.401355620034385
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.10152798975550217
alpha:      0.1 sigma:      0.3 lr:    0.001 Epochs: 4000 M samples: 10 Log Loss:       0.3227, AUPRC: 0.4022513520959108
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.2962604040238713
alpha:      0.1 sigma:      0.3 lr:    0.001 Epochs: 1000 M samples: 100 Log Loss:       0.4399, AUPRC: 0.3990293729760944
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.1865181217773526
alpha:      0.1 sigma:      0.3 lr:    0.001 Epochs: 2000 M samples: 100 Log Loss:       0.3559, AUPRC: 0.40119454241466407
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.1016294482095429
alpha:      0.1 sigma:      0.3 lr:    0.001 Epochs: 4000 M samples: 100 Log Loss:       0.3224, AUPRC: 0.40247999777278154
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.0806563200856313
alpha:      0.1 sigma:      0.3 lr:     0.01 Epochs: 1000 M samples: 1 Log Loss:       0.3210, AUPRC: 0.40107150778558587
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08072320715010906
alpha:      0.1 sigma:      0.3 lr:     0.01 Epochs: 2000 M samples: 1 Log Loss:       0.3207, AUPRC: 0.40259547500460147
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08213547101631738
alpha:      0.1 sigma:      0.3 lr:     0.01 Epochs: 4000 M samples: 1 Log Loss:       0.3207, AUPRC: 0.40234633681442444
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.0817349454336892
alpha:      0.1 sigma:      0.3 lr:     0.01 Epochs: 1000 M samples: 10 Log Loss:       0.3207, AUPRC: 0.40242157300930703
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08177743667904555
alpha:      0.1 sigma:      0.3 lr:     0.01 Epochs: 2000 M samples: 10 Log Loss:       0.3208, AUPRC: 0.4022969594879363
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08211331155685782
alpha:      0.1 sigma:      0.3 lr:     0.01 Epochs: 4000 M samples: 10 Log Loss:       0.3208, AUPRC: 0.402510040470649
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08198405781430408
alpha:      0.1 sigma:      0.3 lr:     0.01 Epochs: 1000 M samples: 100 Log Loss:       0.3207, AUPRC: 0.4021536191228832
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08184119336170624
alpha:      0.1 sigma:      0.3 lr:     0.01 Epochs: 2000 M samples: 100 Log Loss:       0.3207, AUPRC: 0.40253643577045417
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08210828015912146
alpha:      0.1 sigma:      0.3 lr:     0.01 Epochs: 4000 M samples: 100 Log Loss:       0.3207, AUPRC: 0.4024660059330494
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.2955034163652263
alpha:      0.1 sigma:      0.5 lr:    0.001 Epochs: 1000 M samples: 1 Log Loss:       0.4630, AUPRC: 0.3908313000323072
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.18091727738725838
alpha:      0.1 sigma:      0.5 lr:    0.001 Epochs: 2000 M samples: 1 Log Loss:       0.3684, AUPRC: 0.39467734474863087
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.09781392547345724
alpha:      0.1 sigma:      0.5 lr:    0.001 Epochs: 4000 M samples: 1 Log Loss:       0.3247, AUPRC: 0.40155065341311313
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.2928446090021813
alpha:      0.1 sigma:      0.5 lr:    0.001 Epochs: 1000 M samples: 10 Log Loss:       0.4525, AUPRC: 0.3940820186897658
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.18142809666613413
alpha:      0.1 sigma:      0.5 lr:    0.001 Epochs: 2000 M samples: 10 Log Loss:       0.3627, AUPRC: 0.4000762952812892
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.09866620543875193
alpha:      0.1 sigma:      0.5 lr:    0.001 Epochs: 4000 M samples: 10 Log Loss:       0.3226, AUPRC: 0.4022622035563123
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.2933352497992894
alpha:      0.1 sigma:      0.5 lr:    0.001 Epochs: 1000 M samples: 100 Log Loss:       0.4510, AUPRC: 0.39566025175063
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.18227945615915905
alpha:      0.1 sigma:      0.5 lr:    0.001 Epochs: 2000 M samples: 100 Log Loss:       0.3618, AUPRC: 0.3994570802931976
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.09912832807241678
alpha:      0.1 sigma:      0.5 lr:    0.001 Epochs: 4000 M samples: 100 Log Loss:       0.3223, AUPRC: 0.4017971886289175
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.07600676742454834
alpha:      0.1 sigma:      0.5 lr:     0.01 Epochs: 1000 M samples: 1 Log Loss:       0.3207, AUPRC: 0.40241088585277246
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.07994439068383438
alpha:      0.1 sigma:      0.5 lr:     0.01 Epochs: 2000 M samples: 1 Log Loss:       0.3209, AUPRC: 0.40106374706942893
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08156671753260264
alpha:      0.1 sigma:      0.5 lr:     0.01 Epochs: 4000 M samples: 1 Log Loss:       0.3209, AUPRC: 0.40280838366061544
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08007448508271701
alpha:      0.1 sigma:      0.5 lr:     0.01 Epochs: 1000 M samples: 10 Log Loss:       0.3206, AUPRC: 0.4021880755777671
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08120215535826507
alpha:      0.1 sigma:      0.5 lr:     0.01 Epochs: 2000 M samples: 10 Log Loss:       0.3208, AUPRC: 0.40236042404965106
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08202422548783554
alpha:      0.1 sigma:      0.5 lr:     0.01 Epochs: 4000 M samples: 10 Log Loss:       0.3207, AUPRC: 0.40230400995126603
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08052432163740846
alpha:      0.1 sigma:      0.5 lr:     0.01 Epochs: 1000 M samples: 100 Log Loss:       0.3207, AUPRC: 0.4022604588706726
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.0813594155832399
alpha:      0.1 sigma:      0.5 lr:     0.01 Epochs: 2000 M samples: 100 Log Loss:       0.3207, AUPRC: 0.4023089940148119
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08199947304656306
alpha:      0.1 sigma:      0.5 lr:     0.01 Epochs: 4000 M samples: 100 Log Loss:       0.3208, AUPRC: 0.4023239928103423
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.2929592916513852
alpha:      0.1 sigma:      1.0 lr:    0.001 Epochs: 1000 M samples: 1 Log Loss:       0.5094, AUPRC: 0.3882478601342658
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.17007250077087682
alpha:      0.1 sigma:      1.0 lr:    0.001 Epochs: 2000 M samples: 1 Log Loss:       0.4062, AUPRC: 0.38611080931834724
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08316936223109059
alpha:      0.1 sigma:      1.0 lr:    0.001 Epochs: 4000 M samples: 1 Log Loss:       0.3275, AUPRC: 0.3966396242646476
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.28794941030867854
alpha:      0.1 sigma:      1.0 lr:    0.001 Epochs: 1000 M samples: 10 Log Loss:       0.5023, AUPRC: 0.386119384626968
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.16980141862086762
alpha:      0.1 sigma:      1.0 lr:    0.001 Epochs: 2000 M samples: 10 Log Loss:       0.3807, AUPRC: 0.3952049483134496
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08989005301521039
alpha:      0.1 sigma:      1.0 lr:    0.001 Epochs: 4000 M samples: 10 Log Loss:       0.3221, AUPRC: 0.40238269180477765
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.2873214267402507
alpha:      0.1 sigma:      1.0 lr:    0.001 Epochs: 1000 M samples: 100 Log Loss:       0.4729, AUPRC: 0.3883597895785058
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.17067412184181738
alpha:      0.1 sigma:      1.0 lr:    0.001 Epochs: 2000 M samples: 100 Log Loss:       0.3725, AUPRC: 0.3977456938085092
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.09108008633078711
alpha:      0.1 sigma:      1.0 lr:    0.001 Epochs: 4000 M samples: 100 Log Loss:       0.3221, AUPRC: 0.4015773382835894
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.06792899205677139
alpha:      0.1 sigma:      1.0 lr:     0.01 Epochs: 1000 M samples: 1 Log Loss:       0.3213, AUPRC: 0.4033665115742681
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.07744366210779552
alpha:      0.1 sigma:      1.0 lr:     0.01 Epochs: 2000 M samples: 1 Log Loss:       0.3211, AUPRC: 0.40173437624651126
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08034799022014441
alpha:      0.1 sigma:      1.0 lr:     0.01 Epochs: 4000 M samples: 1 Log Loss:       0.3208, AUPRC: 0.4025785924065164
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.07456862457587324
alpha:      0.1 sigma:      1.0 lr:     0.01 Epochs: 1000 M samples: 10 Log Loss:       0.3205, AUPRC: 0.40153618794078316
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.07961109740303536
alpha:      0.1 sigma:      1.0 lr:     0.01 Epochs: 2000 M samples: 10 Log Loss:       0.3208, AUPRC: 0.4024144020144502
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08126888541653836
alpha:      0.1 sigma:      1.0 lr:     0.01 Epochs: 4000 M samples: 10 Log Loss:       0.3208, AUPRC: 0.4020965988983494
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.07592347408151391
alpha:      0.1 sigma:      1.0 lr:     0.01 Epochs: 1000 M samples: 100 Log Loss:       0.3205, AUPRC: 0.40200244295535675
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08013416526855283
alpha:      0.1 sigma:      1.0 lr:     0.01 Epochs: 2000 M samples: 100 Log Loss:       0.3207, AUPRC: 0.40187760416380647
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08165324126935364
alpha:      0.1 sigma:      1.0 lr:     0.01 Epochs: 4000 M samples: 100 Log Loss:       0.3207, AUPRC: 0.40234914113226344
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.2986327835575405
alpha:      0.5 sigma:      0.1 lr:    0.001 Epochs: 1000 M samples: 1 Log Loss:       0.4311, AUPRC: 0.3978365866910054
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.19001913517399624
alpha:      0.5 sigma:      0.1 lr:    0.001 Epochs: 2000 M samples: 1 Log Loss:       0.3550, AUPRC: 0.40151137420777755
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.10338017635036505
alpha:      0.5 sigma:      0.1 lr:    0.001 Epochs: 4000 M samples: 1 Log Loss:       0.3226, AUPRC: 0.4025019387502452
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.2985706031414439
alpha:      0.5 sigma:      0.1 lr:    0.001 Epochs: 1000 M samples: 10 Log Loss:       0.4285, AUPRC: 0.3996362874915662
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.1895212744386083
alpha:      0.5 sigma:      0.1 lr:    0.001 Epochs: 2000 M samples: 10 Log Loss:       0.3544, AUPRC: 0.4015487519129394
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.10300649537074348
alpha:      0.5 sigma:      0.1 lr:    0.001 Epochs: 4000 M samples: 10 Log Loss:       0.3225, AUPRC: 0.40282484654729145
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.29869768082576154
alpha:      0.5 sigma:      0.1 lr:    0.001 Epochs: 1000 M samples: 100 Log Loss:       0.4295, AUPRC: 0.39992836412839916
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.18957560884460148
alpha:      0.5 sigma:      0.1 lr:    0.001 Epochs: 2000 M samples: 100 Log Loss:       0.3539, AUPRC: 0.40162841054732207
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.10305607108859415
alpha:      0.5 sigma:      0.1 lr:    0.001 Epochs: 4000 M samples: 100 Log Loss:       0.3224, AUPRC: 0.4024740792652047
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08216222058276136
alpha:      0.5 sigma:      0.1 lr:     0.01 Epochs: 1000 M samples: 1 Log Loss:       0.3208, AUPRC: 0.40246075457674946
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08136704262045817
alpha:      0.5 sigma:      0.1 lr:     0.01 Epochs: 2000 M samples: 1 Log Loss:       0.3208, AUPRC: 0.40194615797430455
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08170116726090398
alpha:      0.5 sigma:      0.1 lr:     0.01 Epochs: 4000 M samples: 1 Log Loss:       0.3208, AUPRC: 0.40209754144489085
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08240036735530809
alpha:      0.5 sigma:      0.1 lr:     0.01 Epochs: 1000 M samples: 10 Log Loss:       0.3208, AUPRC: 0.40233960176891687
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08166092916188777
alpha:      0.5 sigma:      0.1 lr:     0.01 Epochs: 2000 M samples: 10 Log Loss:       0.3208, AUPRC: 0.4020475776654831
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.0816758956252989
alpha:      0.5 sigma:      0.1 lr:     0.01 Epochs: 4000 M samples: 10 Log Loss:       0.3208, AUPRC: 0.4024086477951312
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.0825402744078945
alpha:      0.5 sigma:      0.1 lr:     0.01 Epochs: 1000 M samples: 100 Log Loss:       0.3207, AUPRC: 0.4022840115330442
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08165020205186715
alpha:      0.5 sigma:      0.1 lr:     0.01 Epochs: 2000 M samples: 100 Log Loss:       0.3207, AUPRC: 0.40239838602578676
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08169254584590468
alpha:      0.5 sigma:      0.1 lr:     0.01 Epochs: 4000 M samples: 100 Log Loss:       0.3207, AUPRC: 0.40235271210245793
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.29723347712819076
alpha:      0.5 sigma:      0.3 lr:    0.001 Epochs: 1000 M samples: 1 Log Loss:       0.4418, AUPRC: 0.39704873621585
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.1861044886743362
alpha:      0.5 sigma:      0.3 lr:    0.001 Epochs: 2000 M samples: 1 Log Loss:       0.3607, AUPRC: 0.39951672288358314
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.10149674134629567
alpha:      0.5 sigma:      0.3 lr:    0.001 Epochs: 4000 M samples: 1 Log Loss:       0.3232, AUPRC: 0.40168189723112635
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.2960259109189952
alpha:      0.5 sigma:      0.3 lr:    0.001 Epochs: 1000 M samples: 10 Log Loss:       0.4410, AUPRC: 0.3977579997382265
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.1866035461169355
alpha:      0.5 sigma:      0.3 lr:    0.001 Epochs: 2000 M samples: 10 Log Loss:       0.3559, AUPRC: 0.4004038121986524
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.10128238625493675
alpha:      0.5 sigma:      0.3 lr:    0.001 Epochs: 4000 M samples: 10 Log Loss:       0.3228, AUPRC: 0.40237823017816055
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.2963829736053364
alpha:      0.5 sigma:      0.3 lr:    0.001 Epochs: 1000 M samples: 100 Log Loss:       0.4382, AUPRC: 0.39911639414420236
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.18650853558180683
alpha:      0.5 sigma:      0.3 lr:    0.001 Epochs: 2000 M samples: 100 Log Loss:       0.3568, AUPRC: 0.4011422583790491
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.10144896104946605
alpha:      0.5 sigma:      0.3 lr:    0.001 Epochs: 4000 M samples: 100 Log Loss:       0.3225, AUPRC: 0.4024753649819888
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08009092514510721
alpha:      0.5 sigma:      0.3 lr:     0.01 Epochs: 1000 M samples: 1 Log Loss:       0.3208, AUPRC: 0.400922360887879
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08138885811806668
alpha:      0.5 sigma:      0.3 lr:     0.01 Epochs: 2000 M samples: 1 Log Loss:       0.3208, AUPRC: 0.4016144440288694
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.0817264281273564
alpha:      0.5 sigma:      0.3 lr:     0.01 Epochs: 4000 M samples: 1 Log Loss:       0.3209, AUPRC: 0.4022255925707713
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08156266322480711
alpha:      0.5 sigma:      0.3 lr:     0.01 Epochs: 1000 M samples: 10 Log Loss:       0.3207, AUPRC: 0.4025822273176856
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08125083667961114
alpha:      0.5 sigma:      0.3 lr:     0.01 Epochs: 2000 M samples: 10 Log Loss:       0.3207, AUPRC: 0.40232984938222743
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08164060237713157
alpha:      0.5 sigma:      0.3 lr:     0.01 Epochs: 4000 M samples: 10 Log Loss:       0.3207, AUPRC: 0.4021325325021531
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08153125302837744
alpha:      0.5 sigma:      0.3 lr:     0.01 Epochs: 1000 M samples: 100 Log Loss:       0.3207, AUPRC: 0.402476796726737
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08138534660372292
alpha:      0.5 sigma:      0.3 lr:     0.01 Epochs: 2000 M samples: 100 Log Loss:       0.3207, AUPRC: 0.40245398046863884
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08161609837420841
alpha:      0.5 sigma:      0.3 lr:     0.01 Epochs: 4000 M samples: 100 Log Loss:       0.3208, AUPRC: 0.4023838812534613
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.29659957412964877
alpha:      0.5 sigma:      0.5 lr:    0.001 Epochs: 1000 M samples: 1 Log Loss:       0.4750, AUPRC: 0.3957006456776476
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.18132065813833304
alpha:      0.5 sigma:      0.5 lr:    0.001 Epochs: 2000 M samples: 1 Log Loss:       0.3705, AUPRC: 0.39536708390955483
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.09710945805813691
alpha:      0.5 sigma:      0.5 lr:    0.001 Epochs: 4000 M samples: 1 Log Loss:       0.3242, AUPRC: 0.4001991403125479
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.29306823365502455
alpha:      0.5 sigma:      0.5 lr:    0.001 Epochs: 1000 M samples: 10 Log Loss:       0.4571, AUPRC: 0.3933773835314579
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.18156412078291487
alpha:      0.5 sigma:      0.5 lr:    0.001 Epochs: 2000 M samples: 10 Log Loss:       0.3597, AUPRC: 0.39883841323936864
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.09857087607186853
alpha:      0.5 sigma:      0.5 lr:    0.001 Epochs: 4000 M samples: 10 Log Loss:       0.3227, AUPRC: 0.40153658397787867
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.2931374660679116
alpha:      0.5 sigma:      0.5 lr:    0.001 Epochs: 1000 M samples: 100 Log Loss:       0.4514, AUPRC: 0.39817359996119134
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.18221061301505223
alpha:      0.5 sigma:      0.5 lr:    0.001 Epochs: 2000 M samples: 100 Log Loss:       0.3592, AUPRC: 0.398334396281806
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.09898287626889479
alpha:      0.5 sigma:      0.5 lr:    0.001 Epochs: 4000 M samples: 100 Log Loss:       0.3224, AUPRC: 0.40260167915631917
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.07673976401904047
alpha:      0.5 sigma:      0.5 lr:     0.01 Epochs: 1000 M samples: 1 Log Loss:       0.3205, AUPRC: 0.40177623729533907
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08085410317825975
alpha:      0.5 sigma:      0.5 lr:     0.01 Epochs: 2000 M samples: 1 Log Loss:       0.3210, AUPRC: 0.4033007913205531
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08132294668406034
alpha:      0.5 sigma:      0.5 lr:     0.01 Epochs: 4000 M samples: 1 Log Loss:       0.3207, AUPRC: 0.4020340137738971
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.07999312055226437
alpha:      0.5 sigma:      0.5 lr:     0.01 Epochs: 1000 M samples: 10 Log Loss:       0.3207, AUPRC: 0.4016402437317924
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08065624936987158
alpha:      0.5 sigma:      0.5 lr:     0.01 Epochs: 2000 M samples: 10 Log Loss:       0.3207, AUPRC: 0.40190594042235595
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08152186246716488
alpha:      0.5 sigma:      0.5 lr:     0.01 Epochs: 4000 M samples: 10 Log Loss:       0.3208, AUPRC: 0.4025876188155223
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.0800643872131216
alpha:      0.5 sigma:      0.5 lr:     0.01 Epochs: 1000 M samples: 100 Log Loss:       0.3207, AUPRC: 0.4018823774418074
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08088460193770843
alpha:      0.5 sigma:      0.5 lr:     0.01 Epochs: 2000 M samples: 100 Log Loss:       0.3207, AUPRC: 0.40213312544227775
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08150884942155487
alpha:      0.5 sigma:      0.5 lr:     0.01 Epochs: 4000 M samples: 100 Log Loss:       0.3208, AUPRC: 0.40233109280310625
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.2926470931200863
alpha:      0.5 sigma:      1.0 lr:    0.001 Epochs: 1000 M samples: 1 Log Loss:       0.5228, AUPRC: 0.38353529469441244
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.1675099310095115
alpha:      0.5 sigma:      1.0 lr:    0.001 Epochs: 2000 M samples: 1 Log Loss:       0.4034, AUPRC: 0.3889252104710912
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08346694181930421
alpha:      0.5 sigma:      1.0 lr:    0.001 Epochs: 4000 M samples: 1 Log Loss:       0.3280, AUPRC: 0.39885838636832194
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.2879825670493895
alpha:      0.5 sigma:      1.0 lr:    0.001 Epochs: 1000 M samples: 10 Log Loss:       0.5012, AUPRC: 0.38512532077538775
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.16906415826373472
alpha:      0.5 sigma:      1.0 lr:    0.001 Epochs: 2000 M samples: 10 Log Loss:       0.3702, AUPRC: 0.39773413393020535
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08950419326746661
alpha:      0.5 sigma:      1.0 lr:    0.001 Epochs: 4000 M samples: 10 Log Loss:       0.3232, AUPRC: 0.40127486136448653
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.28738726562348976
alpha:      0.5 sigma:      1.0 lr:    0.001 Epochs: 1000 M samples: 100 Log Loss:       0.4718, AUPRC: 0.39641583551859005
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.17062905767555048
alpha:      0.5 sigma:      1.0 lr:    0.001 Epochs: 2000 M samples: 100 Log Loss:       0.3757, AUPRC: 0.3936564251104262
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.0909999251809938
alpha:      0.5 sigma:      1.0 lr:    0.001 Epochs: 4000 M samples: 100 Log Loss:       0.3233, AUPRC: 0.4013139547737915
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.06646115213901688
alpha:      0.5 sigma:      1.0 lr:     0.01 Epochs: 1000 M samples: 1 Log Loss:       0.3203, AUPRC: 0.4017866423217138
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.07669860799500608
alpha:      0.5 sigma:      1.0 lr:     0.01 Epochs: 2000 M samples: 1 Log Loss:       0.3208, AUPRC: 0.4004952834850878
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08057012422952846
alpha:      0.5 sigma:      1.0 lr:     0.01 Epochs: 4000 M samples: 1 Log Loss:       0.3208, AUPRC: 0.4019461793852182
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.07411155859550808
alpha:      0.5 sigma:      1.0 lr:     0.01 Epochs: 1000 M samples: 10 Log Loss:       0.3204, AUPRC: 0.40242112805044516
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.07926715360530562
alpha:      0.5 sigma:      1.0 lr:     0.01 Epochs: 2000 M samples: 10 Log Loss:       0.3208, AUPRC: 0.4023887550389852
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08114361643989917
alpha:      0.5 sigma:      1.0 lr:     0.01 Epochs: 4000 M samples: 10 Log Loss:       0.3207, AUPRC: 0.40246632121216175
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.07540693474204008
alpha:      0.5 sigma:      1.0 lr:     0.01 Epochs: 1000 M samples: 100 Log Loss:       0.3206, AUPRC: 0.4016228589254208
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.07957269003121052
alpha:      0.5 sigma:      1.0 lr:     0.01 Epochs: 2000 M samples: 100 Log Loss:       0.3206, AUPRC: 0.4026233667953839
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.0812577958681813
alpha:      0.5 sigma:      1.0 lr:     0.01 Epochs: 4000 M samples: 100 Log Loss:       0.3208, AUPRC: 0.4025283482879959
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.29861917588453435
alpha:      1.0 sigma:      0.1 lr:    0.001 Epochs: 1000 M samples: 1 Log Loss:       0.4297, AUPRC: 0.39769614645684
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.18924676341681018
alpha:      1.0 sigma:      0.1 lr:    0.001 Epochs: 2000 M samples: 1 Log Loss:       0.3553, AUPRC: 0.40147586989142925
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.10326489510410612
alpha:      1.0 sigma:      0.1 lr:    0.001 Epochs: 4000 M samples: 1 Log Loss:       0.3226, AUPRC: 0.4023987486295066
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.2988961433785455
alpha:      1.0 sigma:      0.1 lr:    0.001 Epochs: 1000 M samples: 10 Log Loss:       0.4300, AUPRC: 0.39989658772300873
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.18947253562564592
alpha:      1.0 sigma:      0.1 lr:    0.001 Epochs: 2000 M samples: 10 Log Loss:       0.3537, AUPRC: 0.4015221853073798
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.10305272130838804
alpha:      1.0 sigma:      0.1 lr:    0.001 Epochs: 4000 M samples: 10 Log Loss:       0.3225, AUPRC: 0.4024601029965323
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.29876861762997153
alpha:      1.0 sigma:      0.1 lr:    0.001 Epochs: 1000 M samples: 100 Log Loss:       0.4285, AUPRC: 0.3993395763081502
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.18958685446193965
alpha:      1.0 sigma:      0.1 lr:    0.001 Epochs: 2000 M samples: 100 Log Loss:       0.3555, AUPRC: 0.40141449341396684
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.10303905872948164
alpha:      1.0 sigma:      0.1 lr:    0.001 Epochs: 4000 M samples: 100 Log Loss:       0.3224, AUPRC: 0.40255390393967494
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08193429486416882
alpha:      1.0 sigma:      0.1 lr:     0.01 Epochs: 1000 M samples: 1 Log Loss:       0.3209, AUPRC: 0.40195794106046245
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08154775138182835
alpha:      1.0 sigma:      0.1 lr:     0.01 Epochs: 2000 M samples: 1 Log Loss:       0.3208, AUPRC: 0.4022668327453422
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08163202253267048
alpha:      1.0 sigma:      0.1 lr:     0.01 Epochs: 4000 M samples: 1 Log Loss:       0.3208, AUPRC: 0.40225912901871985
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08245671913306872
alpha:      1.0 sigma:      0.1 lr:     0.01 Epochs: 1000 M samples: 10 Log Loss:       0.3208, AUPRC: 0.4023986746904976
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08169383363946932
alpha:      1.0 sigma:      0.1 lr:     0.01 Epochs: 2000 M samples: 10 Log Loss:       0.3207, AUPRC: 0.40220550955631834
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08171399359652208
alpha:      1.0 sigma:      0.1 lr:     0.01 Epochs: 4000 M samples: 10 Log Loss:       0.3208, AUPRC: 0.4023925385012436
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.0825248569074781
alpha:      1.0 sigma:      0.1 lr:     0.01 Epochs: 1000 M samples: 100 Log Loss:       0.3208, AUPRC: 0.40228529479516395
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08162998494034106
alpha:      1.0 sigma:      0.1 lr:     0.01 Epochs: 2000 M samples: 100 Log Loss:       0.3208, AUPRC: 0.4023439459528108
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08164437419371715
alpha:      1.0 sigma:      0.1 lr:     0.01 Epochs: 4000 M samples: 100 Log Loss:       0.3208, AUPRC: 0.4023316209535293
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.29703738080271713
alpha:      1.0 sigma:      0.3 lr:    0.001 Epochs: 1000 M samples: 1 Log Loss:       0.4396, AUPRC: 0.3978941040021775
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.18623962586400047
alpha:      1.0 sigma:      0.3 lr:    0.001 Epochs: 2000 M samples: 1 Log Loss:       0.3634, AUPRC: 0.39957777451987686
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.10182290965044753
alpha:      1.0 sigma:      0.3 lr:    0.001 Epochs: 4000 M samples: 1 Log Loss:       0.3231, AUPRC: 0.40149249760760625
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.29644722809368
alpha:      1.0 sigma:      0.3 lr:    0.001 Epochs: 1000 M samples: 10 Log Loss:       0.4416, AUPRC: 0.3966440588872092
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.18614226600586106
alpha:      1.0 sigma:      0.3 lr:    0.001 Epochs: 2000 M samples: 10 Log Loss:       0.3559, AUPRC: 0.40068231006910615
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.10133645843019229
alpha:      1.0 sigma:      0.3 lr:    0.001 Epochs: 4000 M samples: 10 Log Loss:       0.3222, AUPRC: 0.4027183716701878
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.29614752976526115
alpha:      1.0 sigma:      0.3 lr:    0.001 Epochs: 1000 M samples: 100 Log Loss:       0.4346, AUPRC: 0.39589966007374755
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.1865669991903499
alpha:      1.0 sigma:      0.3 lr:    0.001 Epochs: 2000 M samples: 100 Log Loss:       0.3560, AUPRC: 0.4013342100047391
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.10148328345678599
alpha:      1.0 sigma:      0.3 lr:    0.001 Epochs: 4000 M samples: 100 Log Loss:       0.3223, AUPRC: 0.40271628733182485
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.07973927930012686
alpha:      1.0 sigma:      0.3 lr:     0.01 Epochs: 1000 M samples: 1 Log Loss:       0.3208, AUPRC: 0.4019202798018686
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08069591210984442
alpha:      1.0 sigma:      0.3 lr:     0.01 Epochs: 2000 M samples: 1 Log Loss:       0.3208, AUPRC: 0.4021209581631265
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08202591299403013
alpha:      1.0 sigma:      0.3 lr:     0.01 Epochs: 4000 M samples: 1 Log Loss:       0.3207, AUPRC: 0.40211170132112356
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08143819433601746
alpha:      1.0 sigma:      0.3 lr:     0.01 Epochs: 1000 M samples: 10 Log Loss:       0.3207, AUPRC: 0.40224142744303265
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.0811816481317332
alpha:      1.0 sigma:      0.3 lr:     0.01 Epochs: 2000 M samples: 10 Log Loss:       0.3208, AUPRC: 0.40246543732267237
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08167033431787808
alpha:      1.0 sigma:      0.3 lr:     0.01 Epochs: 4000 M samples: 10 Log Loss:       0.3208, AUPRC: 0.4023596655844239
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08154580498923847
alpha:      1.0 sigma:      0.3 lr:     0.01 Epochs: 1000 M samples: 100 Log Loss:       0.3207, AUPRC: 0.40242155944697616
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08134446634249026
alpha:      1.0 sigma:      0.3 lr:     0.01 Epochs: 2000 M samples: 100 Log Loss:       0.3208, AUPRC: 0.4022709059118292
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08158776001745195
alpha:      1.0 sigma:      0.3 lr:     0.01 Epochs: 4000 M samples: 100 Log Loss:       0.3207, AUPRC: 0.40242157319060434
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.29681666426797915
alpha:      1.0 sigma:      0.5 lr:    0.001 Epochs: 1000 M samples: 1 Log Loss:       0.4655, AUPRC: 0.39836618617112124
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.1815636070678396
alpha:      1.0 sigma:      0.5 lr:    0.001 Epochs: 2000 M samples: 1 Log Loss:       0.3702, AUPRC: 0.39540862208804506
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.0982675900515317
alpha:      1.0 sigma:      0.5 lr:    0.001 Epochs: 4000 M samples: 1 Log Loss:       0.3243, AUPRC: 0.40193742124303744
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.29320941320464416
alpha:      1.0 sigma:      0.5 lr:    0.001 Epochs: 1000 M samples: 10 Log Loss:       0.4636, AUPRC: 0.39542632950674383
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.18169675023703194
alpha:      1.0 sigma:      0.5 lr:    0.001 Epochs: 2000 M samples: 10 Log Loss:       0.3596, AUPRC: 0.4005120067714612
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.09838061145113927
alpha:      1.0 sigma:      0.5 lr:    0.001 Epochs: 4000 M samples: 10 Log Loss:       0.3222, AUPRC: 0.40273844625550637
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.2933215354619515
alpha:      1.0 sigma:      0.5 lr:    0.001 Epochs: 1000 M samples: 100 Log Loss:       0.4486, AUPRC: 0.3982306192301919
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.18215983305500114
alpha:      1.0 sigma:      0.5 lr:    0.001 Epochs: 2000 M samples: 100 Log Loss:       0.3591, AUPRC: 0.4007224463657464
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.0989383595714596
alpha:      1.0 sigma:      0.5 lr:    0.001 Epochs: 4000 M samples: 100 Log Loss:       0.3222, AUPRC: 0.40227667580951015
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.07538263592606063
alpha:      1.0 sigma:      0.5 lr:     0.01 Epochs: 1000 M samples: 1 Log Loss:       0.3208, AUPRC: 0.40188434373482096
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08013448160963008
alpha:      1.0 sigma:      0.5 lr:     0.01 Epochs: 2000 M samples: 1 Log Loss:       0.3209, AUPRC: 0.40299871832882483
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08106310832704157
alpha:      1.0 sigma:      0.5 lr:     0.01 Epochs: 4000 M samples: 1 Log Loss:       0.3208, AUPRC: 0.4019575164294896
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.07963092775152071
alpha:      1.0 sigma:      0.5 lr:     0.01 Epochs: 1000 M samples: 10 Log Loss:       0.3207, AUPRC: 0.40179057286461467
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08062954053748089
alpha:      1.0 sigma:      0.5 lr:     0.01 Epochs: 2000 M samples: 10 Log Loss:       0.3207, AUPRC: 0.40250050115291475
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08149897933404862
alpha:      1.0 sigma:      0.5 lr:     0.01 Epochs: 4000 M samples: 10 Log Loss:       0.3207, AUPRC: 0.4023935307186282
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08006523012123791
alpha:      1.0 sigma:      0.5 lr:     0.01 Epochs: 1000 M samples: 100 Log Loss:       0.3206, AUPRC: 0.4025114822289737
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08092530691467247
alpha:      1.0 sigma:      0.5 lr:     0.01 Epochs: 2000 M samples: 100 Log Loss:       0.3207, AUPRC: 0.4022828824474367
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08151802440366668
alpha:      1.0 sigma:      0.5 lr:     0.01 Epochs: 4000 M samples: 100 Log Loss:       0.3207, AUPRC: 0.4022901265985213
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.29239477402853264
alpha:      1.0 sigma:      1.0 lr:    0.001 Epochs: 1000 M samples: 1 Log Loss:       0.5141, AUPRC: 0.3831024010638932
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.16958318548472193
alpha:      1.0 sigma:      1.0 lr:    0.001 Epochs: 2000 M samples: 1 Log Loss:       0.4035, AUPRC: 0.3797562805155096
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08422711823344015
alpha:      1.0 sigma:      1.0 lr:    0.001 Epochs: 4000 M samples: 1 Log Loss:       0.3271, AUPRC: 0.3995547990064117
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.2868226428395308
alpha:      1.0 sigma:      1.0 lr:    0.001 Epochs: 1000 M samples: 10 Log Loss:       0.4903, AUPRC: 0.38732351757326755
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.16913016725448812
alpha:      1.0 sigma:      1.0 lr:    0.001 Epochs: 2000 M samples: 10 Log Loss:       0.3753, AUPRC: 0.3911832521685279
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08943495129444505
alpha:      1.0 sigma:      1.0 lr:    0.001 Epochs: 4000 M samples: 10 Log Loss:       0.3242, AUPRC: 0.40151670867453426
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.28695981534266635
alpha:      1.0 sigma:      1.0 lr:    0.001 Epochs: 1000 M samples: 100 Log Loss:       0.4729, AUPRC: 0.38934935379796376
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.17050005874024524
alpha:      1.0 sigma:      1.0 lr:    0.001 Epochs: 2000 M samples: 100 Log Loss:       0.3716, AUPRC: 0.39869734025055825
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.0909925495222755
alpha:      1.0 sigma:      1.0 lr:    0.001 Epochs: 4000 M samples: 100 Log Loss:       0.3227, AUPRC: 0.402490835986651
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.06657246311381705
alpha:      1.0 sigma:      1.0 lr:     0.01 Epochs: 1000 M samples: 1 Log Loss:       0.3204, AUPRC: 0.40207891440426136
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.07612085633111396
alpha:      1.0 sigma:      1.0 lr:     0.01 Epochs: 2000 M samples: 1 Log Loss:       0.3206, AUPRC: 0.40225834475539785
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.07990550343295626
alpha:      1.0 sigma:      1.0 lr:     0.01 Epochs: 4000 M samples: 1 Log Loss:       0.3208, AUPRC: 0.401625356261901
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.07409045689141718
alpha:      1.0 sigma:      1.0 lr:     0.01 Epochs: 1000 M samples: 10 Log Loss:       0.3206, AUPRC: 0.40160418974726037
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.07919493593680557
alpha:      1.0 sigma:      1.0 lr:     0.01 Epochs: 2000 M samples: 10 Log Loss:       0.3206, AUPRC: 0.4027043372732573
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08117220536820238
alpha:      1.0 sigma:      1.0 lr:     0.01 Epochs: 4000 M samples: 10 Log Loss:       0.3207, AUPRC: 0.4023057818401316
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.07539802544908837
alpha:      1.0 sigma:      1.0 lr:     0.01 Epochs: 1000 M samples: 100 Log Loss:       0.3205, AUPRC: 0.4019210343238452
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.07954306208146741
alpha:      1.0 sigma:      1.0 lr:     0.01 Epochs: 2000 M samples: 100 Log Loss:       0.3207, AUPRC: 0.40217556793390274
bias mu: 0.12 target: 0.12
LEARNED BIAS:  0.08122110161467523
alpha:      1.0 sigma:      1.0 lr:     0.01 Epochs: 4000 M samples: 100 Log Loss:       0.3207, AUPRC: 0.4023341987614254
best: {'alpha': 0.5, 'sigma': 1.0, 'lr': 0.01, 'Epochs': 1000, 'M Samples': 1} val logloss=0.3203, val auprc=0.4017866423217138

"""