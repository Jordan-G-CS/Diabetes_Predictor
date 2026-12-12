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
from torch.utils.data import TensorDataset, DataLoader
import math

class ADVIClassifier(nn.Module):
    def __init__(self, x_ND, sigma, alpha, num_epochs, diagonal=True):

        super().__init__()

        self.diagonal = diagonal
        self.num_features = x_ND.shape[1]
        self.alpha = alpha
        self.sigma = sigma
        self.eps = 1e-6
        self.num_epochs = num_epochs
        self.cov_matrix = None
        self.bias_mean = np.log(0.12 / (1 - 0.12))
        self.bias_std = 0.1

        D = self.num_features
       
        if self.diagonal: 
            # self.log_q_sigma = nn.Parameter(torch.full((D,), torch.log(float(sigma))))
            # self.log_q_sigma = nn.Parameter(torch.log(torch.rand(D)))
            self.log_q_sigma = nn.Parameter(torch.full((D,), math.log(sigma)))
        else:
            # note: just realized, for full diag matrix, only worry abt L, so don't even need cov?
            # wait i don't think that's true, actually yh, don't need to worry about reconstructing cov matrix

            # raw_tril is like a scract pad that cholesky factor will build off of
            # Keep in mind though, that this is technically what is being learned
            # but there is math for cholesky factor to ensure it is PD
            self.raw_tril = nn.Parameter(torch.eye(D) * self.sigma)
            self.log_q_sigma = None
            
        self.mu = nn.Parameter(torch.zeros(D))    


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

    # def new_entropy(self):
        
    
    def calc_entropy(self):
        """
        This functions calculates the entropy of the approxiamate posterior
        It uses the cholesky factor

        Output: entropy of approxiamte posterior
        """
        # log_2pi_term = (1 + np.log(2 * np.pi))
        # # half_covariance_term = 0.5 * torch.log(self.variances.detach().numpy())
        # # note: we may not want a detach here as it also requires .clone, and we are also trying
        # # to learn the cov matrix, so we don't want to detach it, there is no variable named variances

        # if self.diagonal:
        #     covariance_term = torch.sum(self.log_q_sigma)
        # else:
        #     L = self.get_cholesky()
        #     log_det_for_chol = torch.sum(torch.log(torch.diagonal(L)))
   
        # return 0.5 * self.num_features * log_2pi_term + covariance_term
        # # double check, should we multiple by 0.5?

        D = self.num_features
        if self.diagonal:
            sum_log_scales = torch.sum(self.log_q_sigma)
        else:
            L = self.get_cholesky()
            sum_log_scales = torch.sum(torch.log(torch.diagonal(L)))

        return 0.5 * D * (1 + math.log(2 * math.pi)) + sum_log_scales

    def draw_sample_from_q(self):
        """
        This function draws a singular sample weight vector from the approxiamate
        posterior using the reparameterization trick.

        Output: a sample weight vector w from the approxiamte posterior
        """
        
        # Perform the reparameterization trick, placing all stochasticity
        # in epsilon.
        # note: check if we need torch.no_grad() here
        
        epsilon = torch.randn(self.num_features)
        if self.diagonal: 
            sigma = torch.exp(self.log_q_sigma)
            return self.mu + sigma * epsilon
        else: 
            sigma = self.get_cholesky()
            return self.mu + sigma @ epsilon

    def calc_nELBO(self, x_ND, y_N):
        """
        This function calculates the ELBO
        """
        w_from_q = self.draw_sample_from_q()
        w_feat = w_from_q[:-1]   # feature weights
        w_bias = w_from_q[-1]    # bias (last column)
        # log_prior_densities = Normal(0, self.alpha).log_prob(w_from_q).sum() # already logs the densities, don't need to log again
        log_prior_densities = (
            Normal(0.0, math.sqrt(self.alpha)).log_prob(w_feat).sum()
            + Normal(self.bias_mean, self.bias_std).log_prob(w_bias)
        )

        recon_logits_ND = x_ND @ w_from_q
        pos_exp_term = torch.nn.functional.softplus(recon_logits_ND)
        neg_exp_term = torch.nn.functional.softplus(-1 * recon_logits_ND)

        log_likely = y_N * neg_exp_term + (1 - y_N) * pos_exp_term

        return log_likely.sum() - log_prior_densities - self.calc_entropy()
    
    def fit(self, x_ND, y_N, lr, M):
        # self.to(device)
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)

        history = []
        X = torch.as_tensor(x_ND, dtype=torch.float32)
        y = torch.as_tensor(y_N, dtype=torch.float32)

        for epoch in range(self.num_epochs):
            optimizer.zero_grad()

            # Monte Carlo estimate of the negative ELBO, averaged over M draws
            nelbo = torch.stack([self.calc_nELBO(X, y) for _ in range(M)]).mean()

            nelbo.backward()
            optimizer.step()

            history.append(nelbo.item())
            # print(f"step {epoch:4d}  nELBO {nelbo.item():.3f}")
            # print()

        if not self.diagonal: 
            with torch.no_grad():
                L = self.get_cholesky()
                self.cov_matrix = L @ L.T

        print("bias mu:", 1 / (1 + math.exp(-1 * self.bias_mean)), "target:", 0.12)
        return history

    def predict_proba(self, x_ND, num_samples=200):
        X = torch.as_tensor(x_ND, dtype=torch.float32)
        with torch.no_grad():
            probs = torch.stack([
                torch.sigmoid(X @ self.draw_sample_from_q())
                for _ in range(num_samples)
            ])
        return probs.mean(dim=0)
        # return {
        #     "mean": probs.mean(dim=0),
        #     "std": probs.std(dim=0),
        #     "lower": torch.quantile(probs, 0.025, dim=0),
        #     "upper": torch.quantile(probs, 0.975, dim=0)
        # }
    
