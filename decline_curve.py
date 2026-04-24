"""
decline_curve.py
----------------
Arps decline curve analysis with Bayesian parameter estimation.

Models implemented:
    - Exponential  (b = 0)
    - Hyperbolic   (0 < b < 1)
    - Harmonic     (b = 1)
    - Modified hyperbolic (hyperbolic transitioning to exponential at Dlim)

Uncertainty quantification:
    - Maximum likelihood estimation (curve_fit)
    - Markov Chain Monte Carlo via Metropolis-Hastings for full posterior
    - P10 / P50 / P90 forecast envelopes

References:
    Arps, J.J. (1945). Analysis of Decline Curves.
    Trans. AIME, 160, 228-247.
"""

import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import norm, lognorm
from dataclasses import dataclass
from typing import Optional


# ---------------------------------------------------------------------------
# Arps rate equations
# ---------------------------------------------------------------------------

def rate_exponential(t: np.ndarray, qi: float, Di: float) -> np.ndarray:
    """q(t) = qi * exp(-Di * t)"""
    return qi * np.exp(-Di * t)


def rate_hyperbolic(t: np.ndarray, qi: float, Di: float, b: float) -> np.ndarray:
    """q(t) = qi / (1 + b*Di*t)^(1/b)"""
    b = np.clip(b, 1e-6, 2.0)
    return qi / (1.0 + b * Di * t) ** (1.0 / b)


def rate_harmonic(t: np.ndarray, qi: float, Di: float) -> np.ndarray:
    """q(t) = qi / (1 + Di * t)"""
    return qi / (1.0 + Di * t)


def rate_modified_hyperbolic(
    t: np.ndarray, qi: float, Di: float, b: float, Dlim: float
) -> np.ndarray:
    """
    Hyperbolic decline until instantaneous D reaches Dlim,
    then switches to exponential. Avoids infinite EUR.
    """
    # Time at which D(t) = Dlim
    b = np.clip(b, 1e-6, 2.0)
    t_lim = (Di / Dlim - 1.0) / (b * Di) if Di > Dlim else 0.0

    q = np.where(
        t <= t_lim,
        rate_hyperbolic(t, qi, Di, b),
        rate_hyperbolic(np.full_like(t, t_lim), qi, Di, b) * np.exp(-Dlim * (t - t_lim)),
    )
    return q


# ---------------------------------------------------------------------------
# Cumulative production (EUR) equations
# ---------------------------------------------------------------------------

def cum_exponential(t: np.ndarray, qi: float, Di: float) -> np.ndarray:
    """Np(t) = qi/Di * (1 - exp(-Di*t))"""
    return (qi / Di) * (1.0 - np.exp(-Di * t))


def cum_hyperbolic(t: np.ndarray, qi: float, Di: float, b: float) -> np.ndarray:
    """Np(t) = qi^b / ((1-b)*Di) * [qi^(1-b) - q(t)^(1-b)]"""
    b = np.clip(b, 1e-6, 0.999)
    qt = rate_hyperbolic(t, qi, Di, b)
    return (qi ** b) / ((1.0 - b) * Di) * (qi ** (1.0 - b) - qt ** (1.0 - b))


def cum_harmonic(t: np.ndarray, qi: float, Di: float) -> np.ndarray:
    """Np(t) = qi/Di * ln(1 + Di*t)"""
    return (qi / Di) * np.log(1.0 + Di * t)


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class DCAPriors:
    """
    Prior distributions for Bayesian DCA.

    All parameters use log-normal priors to enforce positivity.

    Attributes
    ----------
    qi_mean, qi_std : float
        Prior mean and std of initial rate (STB/day or Mscf/day).
    Di_mean, Di_std : float
        Prior mean and std of initial nominal decline rate (1/day).
    b_mean, b_std : float
        Prior mean and std of Arps b exponent. Truncated to [0, 2].
    """
    qi_mean: float = 5000.0
    qi_std: float = 3000.0
    Di_mean: float = 0.005
    Di_std: float = 0.003
    b_mean: float = 0.8
    b_std: float = 0.3


@dataclass
class DCAResult:
    """
    Results from decline curve analysis.

    Attributes
    ----------
    model : str
        Model name ('exponential', 'hyperbolic', 'harmonic', 'modified_hyperbolic').
    params_mle : dict
        Maximum likelihood estimates {qi, Di, b (if applicable)}.
    params_p10, params_p50, params_p90 : dict
        P10/P50/P90 parameter sets from posterior (Bayesian only).
    forecast_times : np.ndarray
        Time array for forecast (days from t=0).
    rate_p50 : np.ndarray
        P50 rate forecast.
    rate_p10 : np.ndarray
        P10 rate forecast (optimistic).
    rate_p90 : np.ndarray
        P90 rate forecast (pessimistic).
    EUR_p10, EUR_p50, EUR_p90 : float
        Estimated ultimate recovery at P10/P50/P90 (same units as qi*t).
    r_squared : float
        R² of MLE fit to historical data.
    posterior_samples : np.ndarray or None
        Raw MCMC samples, shape (n_samples, n_params). None if MLE only.
    """
    model: str
    params_mle: dict
    forecast_times: np.ndarray
    rate_p50: np.ndarray
    rate_p10: np.ndarray
    rate_p90: np.ndarray
    EUR_p10: float
    EUR_p50: float
    EUR_p90: float
    r_squared: float
    params_p10: Optional[dict] = None
    params_p50: Optional[dict] = None
    params_p90: Optional[dict] = None
    posterior_samples: Optional[np.ndarray] = None


# ---------------------------------------------------------------------------
# Fitter class
# ---------------------------------------------------------------------------

class DCAnalysis:
    """
    Decline curve analysis engine.

    Parameters
    ----------
    time : np.ndarray
        Production time (days). Must start at or near 0.
    rate : np.ndarray
        Production rate (STB/day or Mscf/day).
    model : str
        One of 'exponential', 'hyperbolic', 'harmonic', 'modified_hyperbolic'.
        Default: 'hyperbolic'.
    Dlim : float
        Terminal decline for modified hyperbolic (1/day). Default 0.0005 (~18%/yr).
    """

    MODELS = ("exponential", "hyperbolic", "harmonic", "modified_hyperbolic")

    def __init__(
        self,
        time: np.ndarray,
        rate: np.ndarray,
        model: str = "hyperbolic",
        Dlim: float = 0.0005,
    ):
        if model not in self.MODELS:
            raise ValueError(f"model must be one of {self.MODELS}")
        self.t = np.asarray(time, dtype=float)
        self.q = np.asarray(rate, dtype=float)
        self.model = model
        self.Dlim = Dlim

    # ------------------------------------------------------------------
    # MLE fitting
    # ------------------------------------------------------------------

    def _mle_fit(self):
        qi0 = self.q[0]
        Di0 = 0.005

        if self.model == "exponential":
            def fn(t, qi, Di): return rate_exponential(t, qi, Di)
            p0, bounds = [qi0, Di0], ([0, 1e-8], [qi0 * 5, 1.0])
            popt, pcov = curve_fit(fn, self.t, self.q, p0=p0, bounds=bounds, maxfev=10000)
            params = {"qi": popt[0], "Di": popt[1]}

        elif self.model == "harmonic":
            def fn(t, qi, Di): return rate_harmonic(t, qi, Di)
            p0, bounds = [qi0, Di0], ([0, 1e-8], [qi0 * 5, 1.0])
            popt, pcov = curve_fit(fn, self.t, self.q, p0=p0, bounds=bounds, maxfev=10000)
            params = {"qi": popt[0], "Di": popt[1]}

        elif self.model == "hyperbolic":
            def fn(t, qi, Di, b): return rate_hyperbolic(t, qi, Di, b)
            p0 = [qi0, Di0, 0.8]
            bounds = ([0, 1e-8, 0.01], [qi0 * 5, 1.0, 1.99])
            popt, pcov = curve_fit(fn, self.t, self.q, p0=p0, bounds=bounds, maxfev=10000)
            params = {"qi": popt[0], "Di": popt[1], "b": popt[2]}

        else:  # modified_hyperbolic
            def fn(t, qi, Di, b): return rate_modified_hyperbolic(t, qi, Di, b, self.Dlim)
            p0 = [qi0, Di0, 0.8]
            bounds = ([0, 1e-8, 0.01], [qi0 * 5, 1.0, 1.99])
            popt, pcov = curve_fit(fn, self.t, self.q, p0=p0, bounds=bounds, maxfev=10000)
            params = {"qi": popt[0], "Di": popt[1], "b": popt[2]}

        q_pred = self._predict_rate(self.t, params)
        ss_res = np.sum((self.q - q_pred) ** 2)
        ss_tot = np.sum((self.q - np.mean(self.q)) ** 2)
        r2 = 1.0 - ss_res / ss_tot

        return params, r2

    def _predict_rate(self, t: np.ndarray, params: dict) -> np.ndarray:
        qi, Di = params["qi"], params["Di"]
        b = params.get("b", None)
        if self.model == "exponential":
            return rate_exponential(t, qi, Di)
        elif self.model == "harmonic":
            return rate_harmonic(t, qi, Di)
        elif self.model == "hyperbolic":
            return rate_hyperbolic(t, qi, Di, b)
        else:
            return rate_modified_hyperbolic(t, qi, Di, b, self.Dlim)

    def _predict_cum(self, t: np.ndarray, params: dict) -> np.ndarray:
        qi, Di = params["qi"], params["Di"]
        b = params.get("b", None)
        if self.model == "exponential":
            return cum_exponential(t, qi, Di)
        elif self.model == "harmonic":
            return cum_harmonic(t, qi, Di)
        else:
            return cum_hyperbolic(t, qi, Di, b)

    # ------------------------------------------------------------------
    # Bayesian MCMC (Metropolis-Hastings)
    # ------------------------------------------------------------------

    def _log_likelihood(self, params: dict, sigma: float = None) -> float:
        q_pred = self._predict_rate(self.t, params)
        if sigma is None:
            sigma = np.std(self.q - q_pred) + 1.0
        resid = self.q - q_pred
        return -0.5 * np.sum((resid / sigma) ** 2)

    def _log_prior(self, params: dict, priors: DCAPriors) -> float:
        qi, Di = params["qi"], params["Di"]
        b = params.get("b", 0.8)

        if qi <= 0 or Di <= 0 or b < 0 or b > 2:
            return -np.inf

        lp = (
            norm.logpdf(qi, priors.qi_mean, priors.qi_std)
            + norm.logpdf(Di, priors.Di_mean, priors.Di_std)
            + norm.logpdf(b, priors.b_mean, priors.b_std)
        )
        return lp

    def _mcmc(
        self,
        start_params: dict,
        priors: DCAPriors,
        n_samples: int = 3000,
        n_burn: int = 500,
        step_scale: float = 0.05,
    ) -> np.ndarray:
        """
        Metropolis-Hastings sampler.

        Returns
        -------
        samples : np.ndarray, shape (n_samples, n_params)
        """
        keys = list(start_params.keys())
        current = np.array([start_params[k] for k in keys])
        scale = np.abs(current) * step_scale + 1e-10

        samples = []
        log_post_current = (
            self._log_likelihood({k: v for k, v in zip(keys, current)})
            + self._log_prior({k: v for k, v in zip(keys, current)}, priors)
        )

        for i in range(n_samples + n_burn):
            proposal = current + np.random.normal(0, scale)
            p_dict = {k: v for k, v in zip(keys, proposal)}

            log_post_prop = (
                self._log_likelihood(p_dict)
                + self._log_prior(p_dict, priors)
            )

            log_alpha = log_post_prop - log_post_current
            if np.log(np.random.rand()) < log_alpha:
                current = proposal
                log_post_current = log_post_prop

            if i >= n_burn:
                samples.append(current.copy())

        return np.array(samples)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit_mle(
        self,
        forecast_years: float = 20.0,
        q_aban: float = 50.0,
    ) -> DCAResult:
        """
        Fit decline curve using maximum likelihood only.

        Parameters
        ----------
        forecast_years : float
            Length of rate forecast in years.
        q_aban : float
            Abandonment rate (same units as input rate). EUR computed to this rate.

        Returns
        -------
        DCAResult
        """
        params_mle, r2 = self._mle_fit()
        t_forecast = np.arange(0, forecast_years * 365 + 1, 30.0)
        rate_fc = self._predict_rate(t_forecast, params_mle)

        # EUR: integrate to abandonment or end of forecast
        t_aban = t_forecast[rate_fc >= q_aban]
        t_end = t_aban[-1] if len(t_aban) > 0 else t_forecast[-1]
        EUR = self._predict_cum(np.array([t_end]), params_mle)[0]

        return DCAResult(
            model=self.model,
            params_mle=params_mle,
            forecast_times=t_forecast,
            rate_p50=rate_fc,
            rate_p10=rate_fc,
            rate_p90=rate_fc,
            EUR_p10=EUR,
            EUR_p50=EUR,
            EUR_p90=EUR,
            r_squared=r2,
        )

    def fit_bayesian(
        self,
        priors: Optional[DCAPriors] = None,
        n_samples: int = 3000,
        forecast_years: float = 20.0,
        q_aban: float = 50.0,
    ) -> DCAResult:
        """
        Fit decline curve with full Bayesian MCMC uncertainty quantification.

        P10 = optimistic (high EUR), P90 = pessimistic (low EUR).

        Parameters
        ----------
        priors : DCAPriors or None
            Prior distributions. If None, uses defaults.
        n_samples : int
            Number of posterior samples.
        forecast_years : float
            Forecast horizon (years).
        q_aban : float
            Abandonment rate for EUR calculation.

        Returns
        -------
        DCAResult with full P10/P50/P90 envelopes and posterior_samples.
        """
        if priors is None:
            priors = DCAPriors(qi_mean=self.q[0], qi_std=self.q[0] * 0.5)

        params_mle, r2 = self._mle_fit()
        samples = self._mcmc(params_mle, priors, n_samples=n_samples)

        t_forecast = np.arange(0, forecast_years * 365 + 1, 30.0)
        keys = list(params_mle.keys())

        # Generate rate forecasts for all posterior samples
        all_rates = np.array([
            self._predict_rate(t_forecast, {k: v for k, v in zip(keys, s)})
            for s in samples
        ])

        # P10/P50/P90 rate envelopes (P10 = high, P90 = low for rate)
        rate_p10 = np.percentile(all_rates, 90, axis=0)  # optimistic
        rate_p50 = np.percentile(all_rates, 50, axis=0)
        rate_p90 = np.percentile(all_rates, 10, axis=0)  # pessimistic

        # EUR distribution
        EURs = []
        for s in samples:
            p = {k: v for k, v in zip(keys, s)}
            q_fc = self._predict_rate(t_forecast, p)
            t_aban = t_forecast[q_fc >= q_aban]
            t_end = t_aban[-1] if len(t_aban) > 0 else t_forecast[-1]
            EURs.append(self._predict_cum(np.array([t_end]), p)[0])
        EURs = np.array(EURs)

        EUR_p10 = np.percentile(EURs, 90)
        EUR_p50 = np.percentile(EURs, 50)
        EUR_p90 = np.percentile(EURs, 10)

        # P10/P50/P90 parameter sets (by EUR percentile)
        idx_p50 = np.argsort(EURs)[len(EURs) // 2]
        idx_p10 = np.argsort(EURs)[int(len(EURs) * 0.9)]
        idx_p90 = np.argsort(EURs)[int(len(EURs) * 0.1)]

        def _to_dict(s): return {k: v for k, v in zip(keys, s)}

        return DCAResult(
            model=self.model,
            params_mle=params_mle,
            params_p10=_to_dict(samples[idx_p10]),
            params_p50=_to_dict(samples[idx_p50]),
            params_p90=_to_dict(samples[idx_p90]),
            forecast_times=t_forecast,
            rate_p50=rate_p50,
            rate_p10=rate_p10,
            rate_p90=rate_p90,
            EUR_p10=EUR_p10,
            EUR_p50=EUR_p50,
            EUR_p90=EUR_p90,
            r_squared=r2,
            posterior_samples=samples,
        )


# ---------------------------------------------------------------------------
# Example dataset — synthetic UKCS oil producer
# ---------------------------------------------------------------------------

def example_ukcs_producer() -> tuple[np.ndarray, np.ndarray]:
    """
    Synthetic oil production history for a UKCS producer.

    Hyperbolic decline with noise. True parameters:
        qi = 8500 STB/day, Di = 0.0045/day, b = 0.75

    Returns
    -------
    time : np.ndarray  (days)
    rate : np.ndarray  (STB/day)
    """
    np.random.seed(42)
    t = np.arange(0, 365 * 8, 30, dtype=float)
    true_params = dict(qi=8500.0, Di=0.0045, b=0.75)
    q_true = rate_hyperbolic(t, **true_params)
    noise = np.random.normal(0, q_true * 0.04)
    q_obs = np.maximum(q_true + noise, 10.0)
    return t, q_obs
