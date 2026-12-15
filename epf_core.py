"""
Bayesian processes shared by the synthetic and real-data pipelines
---------------------------------------------------------------------------------
Conjugate Normal-Inverse-Gamma (NIG) linear regression:

    y | beta, s2 ~ N(X beta, s2 I),  beta | s2 ~ N(0, s2 / lam0 * I),  s2 ~ InvGamma(a0, b0)

  * fit_nig       closed-form posterior + log model evidence
  * predictive    frozen scipy distributions for a new input x*
                  (layer 2 plug-in Gaussian, layer 3 Student-t posterior predictive)
  * tempered_logw tempered BMA weights  w_k ~ exp(eta * log evidence_k)
  * mixture_cdf / mixture_ppf  mixture of frozen distributions

The target is standardised inside each window by the caller; `predictive` maps
the distributions back to the original price scale (so no Jacobian is needed).
"""
import numpy as np
from scipy.optimize import brentq
from scipy.special import gammaln, logsumexp
from scipy.stats import norm, t as student_t


def fit_nig(X, y, lam0=0.01, a0=1.0, b0=1.0):
    """Posterior of the NIG model (prior mean 0) and the log evidence."""
    n, p = X.shape

    # Eqs. (10)–(11): solve for mu_n without forming the inverse of Lam_n.
    Lam_n = lam0 * np.eye(p) + X.T @ X
    Xty = X.T @ y
    mu_n = np.linalg.solve(Lam_n, Xty)
    a_n = a0 + n / 2
    b_n = b0 + 0.5 * (y @ y - mu_n @ Xty)

    # Eq. (17): compute the evidence in log space.
    logdet_0 = p * np.log(lam0)
    _, logdet_n = np.linalg.slogdet(Lam_n)
    log_ev = (
        -0.5 * n * np.log(2 * np.pi)
        + 0.5 * (logdet_0 - logdet_n)
        + a0 * np.log(b0) - a_n * np.log(b_n)
        + gammaln(a_n) - gammaln(a0)
    )
    return dict(mu=mu_n, Lam=Lam_n, a=a_n, b=b_n, log_ev=log_ev)


def predictive(fit, x, y_mean=0.0, y_scale=1.0):
    """Distributions for y* given the (standardised) design row x.

    Returns (ppd, plug_in, point):
      ppd     Student-t posterior predictive  (layer 3)
      plug_in Gaussian with plug-in posterior-mean variance  (layer 2)
      point   posterior-mean prediction  (layer 1)
    """
    a_n, b_n = fit["a"], fit["b"]
    point = y_mean + y_scale * (x @ fit["mu"])

    # Eq. (13): the plug-in Gaussian uses the posterior mean noise variance.
    noise_variance = b_n / (a_n - 1.0)
    plug_in = norm(loc=point, scale=y_scale * np.sqrt(noise_variance))

    # Eq. (15): the Student-t scale is not its standard deviation.
    leverage = x @ np.linalg.solve(fit["Lam"], x)
    t_scale = np.sqrt(b_n / a_n * (1.0 + leverage))
    ppd = student_t(df=2 * a_n, loc=point, scale=y_scale * t_scale)
    return ppd, plug_in, point


def tempered_logw(log_ev, eta):
    """Log weights (Eq. 22): eta=0 gives equal weights, eta=1 standard BMA."""
    log_scores = eta * np.asarray(log_ev, dtype=float)
    return log_scores - logsumexp(log_scores)


def mixture_cdf(v, comps, w):
    """Evaluate the Layer 4 mixture CDF using normalised weights (Section 2.8)."""
    return sum(weight * component.cdf(v) for weight, component in zip(w, comps))


def mixture_ppf(q, comps, w):
    """Quantile of a mixture of frozen distributions (brentq, automatic bracket)."""
    # Section 2.8: the component quantiles bracket the mixture quantile.
    quantiles = [component.ppf(q) for component in comps]
    lo, hi = min(quantiles), max(quantiles)
    if hi - lo < 1e-12:
        return lo

    def cdf_error(v):
        return mixture_cdf(v, comps, w) - q

    # Rounding can put the root at an endpoint when one model dominates.
    if cdf_error(lo) >= 0:
        return lo
    if cdf_error(hi) <= 0:
        return hi
    return brentq(cdf_error, lo, hi, xtol=1e-9)
