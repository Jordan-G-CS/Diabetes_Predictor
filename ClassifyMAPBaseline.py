"""
    ClassifyMAPBaseline.py

    Authors: Jordan Gasaatura, Andrew Bacigalupi, Kene Olusanya
    Date: 2026-11-22
    Description: Driver file for diabetes classification using MAP estimate 
                 of Bayesian Logistic Regression based on CDC Health 
                 Indicator Data.
"""

import time

# Data and ML libraries
import numpy as np
import pandas as pd
import sklearn.linear_model
import sklearn.metrics
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# Plotting libraries
import matplotlib.pyplot as plt
plt.style.use('seaborn-v0_8')
import seaborn as sns

df = pd.read_csv('data/CDCDiabetesFullBinary.csv')

# x_ND = features, y_N = target labels

y_N = np.array(df['Diabetes_binary'])
x_ND = np.array(df.iloc[:, 1:])

# Train-Test split of data
X_train, X_test, y_train, y_test = train_test_split(
    x_ND, y_N, 
    stratify=y_N,
    test_size=0.2,    # 80% train, 20% test
    random_state=42   # Ensures reproducible results
)


pipeline = sklearn.pipeline.Pipeline(
           steps = [
             ('logreg', 
               sklearn.linear_model.LogisticRegression(max_iter=1000))
           ])

param_grid = [
    {
        "logreg__C": [0.001, 0.01, 0.1, 1, 10, 100],
        "logreg__solver": ["lbfgs", "saga"],
        "logreg__class_weight": [None, 'balanced', {0: 1, 1: 3},
                                                   {0: 1, 1: 5}]
    }
]

start_time = time.perf_counter()

# Use StratifiedKFold to preserve class proportions in every fold
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
grid = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=5,
    scoring="recall",
    n_jobs=-1,
)
grid.fit(X_train, y_train)

print("Best params:", grid.best_params_)
print("Best CV score:", grid.best_score_)
print("Best estimator:", grid.best_estimator_)

end_time = time.perf_counter()
print(f"Completed Grid Search in : {end_time - start_time:.4f} seconds")

"""
Best params: {'logreg__C': 100, 'logreg__class_weight': None, 'logreg__solver': 'lbfgs'}
Best CV score: 0.4074420601679112
Best estimator: Pipeline(steps=[('logreg', LogisticRegression(C=100, max_iter=1000))])
Completed Grid Search in : 482.4753 seconds

This is not an objectively great AUPRC, however our random baseline is 0.13, 
so it is 3x that.

[[42622  1045]
 [ 5954  1115]]
              precision    recall  f1-score   support

         0.0       0.88      0.98      0.92     43667
         1.0       0.52      0.16      0.24      7069

    accuracy                           0.86     50736
   macro avg       0.70      0.57      0.58     50736
weighted avg       0.83      0.86      0.83     50736
"""
model = grid.best_estimator_
model.fit(X_train, y_train)

# 2. Predict on test data
y_pred = model.predict(X_test)

cm = confusion_matrix(y_test, y_pred)
print(cm)

print(classification_report(y_test, y_pred))

"""
Best params: {'logreg__C': 1, 'logreg__class_weight': 'balanced', 'logreg__solver': 'lbfgs'}
Best CV score: 0.76588780628726
Best estimator: Pipeline(steps=[('logreg',
                 LogisticRegression(C=1, class_weight='balanced',
                                    max_iter=1000))])
Completed Grid Search in : 411.8614 seconds
[[31739 11928]
 [ 1691  5378]]
              precision    recall  f1-score   support

         0.0       0.95      0.73      0.82     43667
         1.0       0.31      0.76      0.44      7069

    accuracy                           0.73     50736
   macro avg       0.63      0.74      0.63     50736
weighted avg       0.86      0.73      0.77     50736
"""




