"""
    ADVIClassifier.py

    Author: Jordan Gasaatura, Kene Olusanya, Andrew Bacigalupi
    Date: 2026-12-09
    Description:
"""


import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.distributions import Normal

class ADVIClassifier():
    def __init__(self, num_features, mu, sigma, alpha, diagonal=True):
        self.diagonal = diagonal
        self.num_features = num_features
        self.alpha = alpha
        self.sigma = sigma

        D = self.num_features
       
        if self.diagonal: 
            self.log_q_sigma = nn.Parameter(torch.full(D, torch.log(float(sigma))))
            self.cov_matrix = None
        else:
            self.cov_matrix = torch.normal(0, 1, size=(D, D), requires_grad=True)
            self.L = torch.linalg.cholesky(self.cov_matrix)
            self.log_q_sigma = None
            
        self.mu = nn.Parameter(torch.rand(D))    

    def calc_entropy(self):
        log_2pi_term = (1 + np.log(2 * np.pi))
        half_covariance_term = 0.5 * torch.log(self.variances.detach().numpy())
        return (self.dim / 2) * log_2pi_term + half_covariance_term

    def draw_sample_from_q(self):
        
        with torch.no_grad():
            # Perform the reparameterization trick, placing all stochasticity
            # in epsilon.
            
            epsilon = torch.randn()
            if self.diagonal: 
                sigma = torch.exp(self.log_q_sigma)
            else: 
                sigma = self.L
            return self.mu + sigma * epsilon

    def calc_nELBO(self, x_ND, y_N, M=1000):
        w_from_q = self.draw_sample_from_q()
        log_prior_densities = torch.log(Normal(0,1).log_prob(w_from_q))

        recon_logits_ND = x_ND @ w_from_q
        pos_exp_term = torch.nn.functional.softplus(recon_logits_ND)
        neg_exp_term = torch.nn.functional.softplus(-1 * recon_logits_ND)

        neglog_likely = y_N * neg_exp_term + (1 - y_N) * pos_exp_term

        average_left_term = torch.mean(neglog_likely + log_prior_densities)
        return (-1 * average_left_term) + (-1 * self.calc_entropy())
    
    def fit(self, x_ND, y_N, optimizer, lr):
        entropy = self.calc_entropy()
        print(entropy)
