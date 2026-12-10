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
        else:
            # note: just realized, for full diag matrix, only worry abt L, so don't even need cov?
            # wait i don't think that's true, actually yh, don't need to worry about reconstructing cov matrix

            # raw_tril is like a scract pad that cholesky factor will build off of
            # Keep in mind though, that this is technically what is being learned
            # but there is math for cholesky factor to ensure it is PD
            self.raw_tril = nn.Parameter(torch.eye(D) * 0.5413)
            self.chol_factor = self.get_cholesky
            self.log_q_sigma = None
            
        self.mu = nn.Parameter(torch.rand(D))    


    def get_cholesky(self) -> torch.Tensor:
        """
        This function calculates the cholesky factor of the raw_tril matrix
        math is done such the the cholesky factor returned will be
        PD (positive definite)
        in the gradient descent, raw_tril is technically being learned,
        But cholesky factor is built ontop of it, so it works
        Note, cholesky factor holds the standard deviations.

        Output: Cholesky factor
        """

        matrx = torch.tril(self.raw_tril, diagonal=-1)
        diag = F.softplus(torch.diagonal(self.raw_tril)) + self.eps
        return matrx + torch.diag_embed(diag)


    def calc_entropy(self):
        """
        This functions calculates the entropy of the approxiamate posterior
        It uses the cholesky factor

        Output: entropy of approxiamte posterior
        """
        log_2pi_term = (1 + np.log(2 * np.pi))
        # half_covariance_term = 0.5 * torch.log(self.variances.detach().numpy())
        # note: we may not want a detach here as it also requires .clone, and we are also trying
        # to learn the cov matrix, so we don't want to detach it, there is no variable named variances


        L = self.chol_factor
        log_det_for_chol = 2.0 * torch.sum(torch.log(torch.diagonal(L)))
        half_covariance_term = 0.5 * log_det_for_chol
        # will definitely remove one of these lines, but will need to explain before I do

        return (self.num_features / 2) * log_2pi_term + half_covariance_term

    def draw_sample_from_q(self):
        """
        This function draws a singular sample weight vector from the approxiamate
        posterior using the reparameterization trick.

        Output: a sample weight vector w from the approxiamte posterior
        """
        
        with torch.no_grad():
            # Perform the reparameterization trick, placing all stochasticity
            # in epsilon.
            # note: check if we need torch.no_grad() here
            
            epsilon = torch.randn(self.num_features)
            if self.diagonal: 
                sigma = torch.exp(self.log_q_sigma)
                return self.mu + sigma * epsilon
            else: 
                sigma = self.chol_factor
                return self.mu + sigma @ epsilon.T

    def calc_nELBO(self, x_ND, y_N, M=1000):
        """
        This function calculates the ELBO
        """
        w_from_q = self.draw_sample_from_q()
        log_prior_densities = Normal(0,1).log_prob(w_from_q) # already logs the densities, don't need to log again
        

        recon_logits_ND = x_ND @ w_from_q
        pos_exp_term = torch.nn.functional.softplus(recon_logits_ND)
        neg_exp_term = torch.nn.functional.softplus(-1 * recon_logits_ND)

        neglog_likely = y_N * neg_exp_term + (1 - y_N) * pos_exp_term

        average_left_term = torch.mean(neglog_likely + log_prior_densities)
        return (-1 * average_left_term) + (-1 * self.calc_entropy())
    
    def fit(self, x_ND, y_N, optimizer, lr):
        # this should just be the code loop that calls calc_nELBO I'm guessing
        entropy = self.calc_entropy()
        print(entropy)

    # For the actual code loop:
        # draw sample w from approx_post
        # calculate fit 
        # calculate entropy
        # add
        # calc_nELBO does the first four steps
        # find ELBO for like M=1000 samples
        # avg ELBO
        # gradient step
        # repeat
