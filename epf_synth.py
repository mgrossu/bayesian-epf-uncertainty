"""Synthetic mixture of three linear regressions (Section 2.3).

One component generates each observation. The generating probabilities vary
periodically and are distinct from the BMA weights estimated from past data.
"""
import numpy as np

COMPONENTS = [
    dict(name="M1", feat=0, intercept=1.0,  beta=2.0,  sigma=0.5),   # low noise
    dict(name="M2", feat=1, intercept=-1.0, beta=-2.5, sigma=2.0),   # high noise
    dict(name="M3", feat=2, intercept=0.5,  beta=1.5,  sigma=1.0),   # medium noise
]


def _generating_weights(t, period, kappa):
    """Return one row of component probabilities per time step (Eq. 2)."""
    K = len(COMPONENTS)
    centres = period * np.arange(K) / K
    phase = 2 * np.pi * (t[:, None] - centres) / period
    raw = np.exp(kappa * np.cos(phase))
    return raw / raw.sum(axis=1, keepdims=True)


def generate(n=1200, period=400.0, kappa=3.0, seed=7):
    """Generate predictors X, observations y and the underlying mixture (z, W)."""
    rng = np.random.default_rng(seed)
    K = len(COMPONENTS)
    # Published results use t=0,...,n-1 for the phase, not 1,...,n as in the text.
    t = np.arange(n)
    W = _generating_weights(t, period, kappa)

    # Keep the seeded draw order: all predictors, all component choices, then noise.
    X = rng.normal(size=(n, K))
    z = np.array([rng.choice(K, p=weights) for weights in W])

    # Eq. (1): only the selected component contributes to each observation.
    y = np.empty(n)
    for i in t:
        component = COMPONENTS[z[i]]
        predictor = X[i, component["feat"]]
        mean = component["intercept"] + component["beta"] * predictor
        y[i] = mean + component["sigma"] * rng.normal()
    return dict(X=X, y=y, z=z, W=W, components=COMPONENTS, t=t)
