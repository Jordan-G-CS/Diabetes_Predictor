# Diabetes_Predictor

This project uses Bayesian Logistic Regression to predict whether or not a person has 
diabetes based on health and lifestyle indicators.

In this project we wanted a level of uncertainty in the prediction, not just
a point estimate. So, we used Automatic Differentiation Variational Inference (ADVI) to 
find a posterior distribution for the model's weight and have a level of uncertainty in
the predictions.

We establish Bayesian Maximum A Posteriori (MAP) estimation as our baseline
and implement two ADVI models to find out whether incorporating parameter
uncertainty and posterior correlations improves predictive performance.

Predictions performance will be based off of AUPRC.


## Table of Contents

- Project Features
- How It Works
- Upgrades
- Results
- Why It Matters
- Tech Stack
- Dataset
- Installation
- Future Improvements

## Project Features

- Binary classification using 21 health and lifestyle indicators.
- Bayesian MAP estimation using L2-regularized logistic regression.
- Custom PyTorch implementation of ADVI.
- Diagonal and full covariance Gaussian posterior approximations.
- Monte Carlo sampling to quantify predictive probability uncertainty.
- Hyperparameter optimization and evaluation on held-out test data.

## How It Works

### Input

The model uses an person's health and lifestyle indicators, including:

- Body Mass Index (BMI)
- Age
- High blood pressure
- High cholesterol
- Physical activity
- Smoking status
- General health

### Data Processing

- The dataset is divided into training, validation, and test sets using
  a 60/20/20 stratified split.
- Stratified splitting preserves the proportion of diabetic and
  non-diabetic people across the datasets.
- Features are standardized using scikit-learn's StandardScaler,
  fitted on the training data.

### Baseline: Bayesian MAP Estimation

We place a zero-mean Gaussian prior over the logistic regression weights:

$$
p(w) = \mathcal{N}(w \mid 0, \alpha^{-1}I)
$$

The likelihood for each observation follows a Bernoulli distribution:

$$
p(t_n \mid x_n,w) = \text{Bernoulli}(t_n \mid \sigma(w^Tx_n))
$$

Because the Gaussian prior and Bernoulli likelihood are not conjugate,
the posterior does not have a closed-form solution.

However, we can still find the mode of the posterior through Maximum
A Posteriori (MAP) estimation (gradient descent):

$$
\hat{w}_{MAP} =
\arg\min_w
\left[
-\log p(w)
-\sum_{n=1}^{N}\log p(t_n \mid x_n,w)
\right]
$$

This objective is equivalent to L2-regularized logistic regression
from scikit learn. This establishes a mathematical connection 
between Bayesian MAP estimation and scikit-learn's LogisticRegression 
implementation.

Although MAP provides a point estimate of the model's weights,
it does not capture uncertainty in those weights.


### Output

- **MAP:** A single predicted probability based on weights found using
  gradient descent
- **ADVI:** A predicted probability obtained by averaging predictions across
  posterior weight samples, alongside the standard deviation of those
  predictions as a measure of uncertainty.

## Upgrades


Both upgrades use Automatic Differentiation Variational Inference (ADVI)
to approximate the intractable posterior distribution over the model's weights.

We define a variational factor:

$$
q(w) = \mathcal{N}(w \mid \mu, \Sigma)
$$

We optimize its parameters by maximizing the Evidence Lower Bound (ELBO):

$$
\mathcal{L}(\mu,\Sigma)=\mathbb{E}_{q(w)}[\log p(t \mid X,w)]-D_{KL}(q(w)\Vert p(w))
$$

Maximizing the ELBO is equivalent to minimizing the KL divergence
between our approximate posterior and the true posterior.

The objective balances fitting the observed data with regularization
from the prior while accounting for uncertainty in the approximate posterior.

We estimate the expectations using Monte Carlo sampling.

### Upgrade 1: Diagonal Covariance ADVI

Our first upgrade uses a mean-field Gaussian approximation:

$$
\Sigma =
\text{diag}(\sigma_1^2,\ldots,\sigma_D^2)
$$

This assumes that the model's weights are independent under the
approximate posterior.

Instead of learning a single value for each weight, the model learns
both a mean and a variance, allowing us to quantify parameter uncertainty.

This upgrade is computationally efficient, however it cannot capture 
posterior correlations between weights.

### Upgrade 2: Full Covariance ADVI

Our second upgrade removes the independence assumption by learning
a full covariance matrix.

To ensure that the covariance matrix remains positive definite
throughout optimization, we parameterize it using its Cholesky factor:

$$
\Sigma = LL^T
$$

where $L$ is a lower triangular matrix with strictly positive
diagonal entries, enforced using the softplus transformation.

Posterior weight samples are generated using the reparameterization trick:

$$
w = \mu + L\epsilon,
\qquad
\epsilon \sim \mathcal{N}(0,I)
$$

This allows gradients to propagate through the sampling process
during optimization.

We hypothesized that modeling posterior dependencies between weights
associated with related health indicators, such as BMI, cholesterol,
and blood pressure, could improve predictive performance.

Both ADVI approaches are implemented within a single PyTorch
ADVIClassifier class.


## Results

### Predictive Performance

Models were evaluated on held-out test data using log loss and Area
Under the Precision-Recall Curve (AUPRC).

| Model | Log Loss (↓) | AUPRC (↑) |
|---|---:|---:|
| Training-Mean Baseline | 0.4037 | 0.1393 |
| MAP (L2 Logistic Regression) | 0.3222 | 0.3942 |
| Diagonal Covariance ADVI | **0.3218** | 0.3936 |
| Full Covariance ADVI | **0.3218** | **0.3942** |

AUPRC was selected because of the significant class imbalance in
the dataset, with approximately 13.9% of the dataset with diabetes.

### Predictive Probability Uncertainty

The following table reports the standard deviations of predicted
probabilities across posterior weight samples, aggregated over
the test set.

| Model | Mean Std. Dev. | Min Std. Dev. | Max Std. Dev. |
|---|---:|---:|---:|
| MAP | 0 | 0 | 0 |
| Diagonal ADVI | 0.0477 | 0.0008 | 0.2554 |
| Full ADVI | 0.0471 | 0.0012 | 0.2525 |

### Analysis

Both ADVI models achieved predictive performance comparable to
scikit-learn's optimized logistic regression implementation while
providing some information about uncertainty.

Our initial hypothesis was proven wrong, the full covariance model did
not meaningfully outperform the diagonal covariance model.

One possible explanation is posterior concentration: given the large
number of observations, the posterior may concentrate around the MAP
estimate, potentially related to the Bernstein–von Mises theorem.

Further investigation is required to determine whether posterior
concentration, optimization limitations, or other factors explain
these results.



## Why It Matters

In healthcare, understanding the uncertainty behind
a prediction can be just as important as the prediction itself.

A false negative may delay further screening, while a false positive
may lead to unnecessary testing. Quantifying uncertainty can provide
additional information when interpreting predictions, especially
in ambiguous cases.

This project explores how Bayesian machine learning can improve
model interpretability without losing predictive performance.



## Tech Stack

### Machine Learning

- PyTorch
- scikit-learn
- NumPy


### Data Processing

- NumPy
- Pandas

### Visualization

- Matplotlib
- Seaborn

### Development

- Python
- Jupyter Notebook


## Dataset

We will be using this data set from here: https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators 

actual data is on kaggle: https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset 

The dataset contains labeled rows of diabetic and non-diabetic patients from 2015, which will be used for training and evaluation.

- **Observations:** 253,680
- **Input features:** 21
- **Target:** Binary diabetes status
- **People with Diabetes:** Approximately 13.9%

## Installation

Clone the repository:

```bash
git clone https://github.com/Jordan-G-CS/Diabetes_Predictor.git
cd Diabetes_Predictor
```

Install the required Python libraries:

```bash
pip install torch scikit-learn numpy pandas matplotlib seaborn
```


## Future Improvements

- Investigate posterior concentration and its relationship to the
  Bernstein–von Mises theorem.
- Experiment with smaller training datasets to evaluate how posterior
  uncertainty changes with sample size.
- Investigate the effect of different prior distributions.
- Explore different feature selection methods.

## Contributors

- Kene Olusanya
- Andrew Bacigalupi
- Jordan Gasaatura
