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



x_ND = torch.eye(40, 40)
y_N = torch.ones_like(x_ND[0])
model = ADVIClassifier(40, np.full(40, 0.5), diagonal=True)
model.fit(x_ND, y_N, Adam, 0.01)