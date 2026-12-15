"""Rank predictors and construct nested models (Sections 3.2–3.3).

The thesis uses the Lasso path; OMP is an optional comparison. Callers pass
only training and validation rows. The resulting ranking stays fixed for test.
"""
import numpy as np
from sklearn.linear_model import lars_path, orthogonal_mp


def _standardise(X, y):
    """Standardise each predictor and centre the response for ranking."""
    scale = X.std(axis=0)
    scale = np.where(scale < 1e-8, 1.0, scale)
    return (X - X.mean(axis=0)) / scale, y - y.mean()


def rank_lasso(X, y):
    """Order in which features enter the Lasso (LARS) path."""
    Z, y_centered = _standardise(X, y)
    _, _, coefficients = lars_path(Z, y_centered, method="lasso")

    # Rank by first entry, even if a coefficient later returns to zero.
    # Predictors that never enter come last, in their original column order.
    first_entry = []
    for path in coefficients:
        active_steps = np.flatnonzero(path)
        first_entry.append(active_steps[0] if active_steps.size else np.inf)
    return list(np.argsort(first_entry, kind="stable"))


def rank_omp(X, y):
    """Order in which features are added by Orthogonal Matching Pursuit."""
    Z, y_centered = _standardise(X, y)
    order = []
    for k in range(1, Z.shape[1] + 1):
        coefficients = orthogonal_mp(Z, y_centered, n_nonzero_coefs=k)
        for feature in np.flatnonzero(coefficients):
            if feature not in order:
                order.append(int(feature))
    return order


def nested_models(order, sizes):
    """Candidate models: the top-k ranked features for each k in `sizes`."""
    return [np.array(order[:k], dtype=int) for k in sizes]
