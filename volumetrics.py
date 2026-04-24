"""
volumetrics.py
--------------
Probabilistic STOIIP / GIIP estimation using correlated Monte Carlo sampling.

Supports:
    - STOIIP and GIIP calculations
    - Correlated and independent parameter sampling
    - Log-normal, normal, triangular, and uniform input distributions
    - P10 / P50 / P90 reporting with full distribution output
    - Tornado sensitivity analysis

The basic volumetric equation for oil:

    STOIIP (STB) = 7758 * A * h * phi * (1 - Sw) / Boi

where:
    7758    = unit conversion (acre-ft to barrels)
    A       = area (acres)
    h       = net pay (ft)
    phi     = porosity (fraction)
    Sw      = water saturation (fraction)
    Boi     = initial oil FVF (RB/STB)
    NTG     = net-to-gross (fraction) — optionally multiplied into h
"""

import numpy as np
from scipy import stats
from dataclasses import dataclass, field
from typing import Optional, Literal
import warnings


# ---------------------------------------------------------------------------
# Input parameter distributions
# ---------------------------------------------------------------------------

DistType = Literal["lognormal", "normal", "triangular", "uniform"]


@dataclass
class VolumetricParam:
    """
    A single uncertain volumetric input parameter with a probability distribution.

    Parameters
    ----------
    name : str
        Parameter name (e.g. 'area', 'porosity').
    dist : str
        Distribution type: 'lognormal', 'normal', 'triangular', 'uniform'.
    p10, p50, p90 : float
        Percentile inputs. Used to fit the distribution.
        For triangular: p10=min, p50=mode, p90=max.
        For uniform: p10=min, p90=max (p50 ignored).
    unit : str
        Display unit for reporting.
    """
    name: str
    dist: DistType
    p10: float
    p50: float
    p90: float
    unit: str = ""

    def _fit_lognormal(self):
        """Fit log-normal from P10 and P90."""
        ln10 = np.log(self.p10)
        ln90 = np.log(self.p90)
        mu = (ln10 + ln90) / 2.0
        sigma = (ln90 - ln10) / (2 * stats.norm.ppf(0.90))
        return mu, sigma

    def _fit_normal(self):
        """Fit normal from P10 and P90."""
        mu = self.p50
        sigma = (self.p90 - self.p10) / (2 * stats.norm.ppf(0.90))
        return mu, sigma

    def sample(self, n: int, seed: Optional[int] = None) -> np.ndarray:
        """
        Draw n independent samples from this parameter's distribution.

        Parameters
        ----------
        n : int
            Number of samples.
        seed : int or None
            Random seed for reproducibility.

        Returns
        -------
        samples : np.ndarray, shape (n,)
        """
        rng = np.random.default_rng(seed)

        if self.dist == "lognormal":
            mu, sigma = self._fit_lognormal()
            # Sample from standard normal and transform
            z = rng.standard_normal(n)
            return np.exp(mu + sigma * z)

        elif self.dist == "normal":
            mu, sigma = self._fit_normal()
            return rng.normal(mu, sigma, n)

        elif self.dist == "triangular":
            # p10=low, p50=mode, p90=high for triangular
            return rng.triangular(self.p10, self.p50, self.p90, n)

        elif self.dist == "uniform":
            return rng.uniform(self.p10, self.p90, n)

        else:
            raise ValueError(f"Unknown distribution type: {self.dist}")

    def sample_standard_normal(self, z: np.ndarray) -> np.ndarray:
        """
        Transform standard normal samples z ~ N(0,1) to this distribution.

        Used for correlated sampling — the correlation structure is applied
        to standard normal samples, which are then transformed here.

        Parameters
        ----------
        z : np.ndarray
            Standard normal samples, shape (n,).

        Returns
        -------
        samples : np.ndarray, shape (n,)
        """
        p = stats.norm.cdf(z)  # convert z to cumulative probability

        if self.dist == "lognormal":
            mu, sigma = self._fit_lognormal()
            return np.exp(mu + sigma * z)

        elif self.dist == "normal":
            mu, sigma = self._fit_normal()
            return mu + sigma * z

        elif self.dist == "triangular":
            # Inverse CDF (quantile function) of triangular distribution
            return stats.triang.ppf(
                p,
                c=(self.p50 - self.p10) / (self.p90 - self.p10),
                loc=self.p10,
                scale=self.p90 - self.p10,
            )

        elif self.dist == "uniform":
            return self.p10 + p * (self.p90 - self.p10)

        else:
            raise ValueError(f"Unknown distribution type: {self.dist}")


# ---------------------------------------------------------------------------
# Correlation matrix helper
# ---------------------------------------------------------------------------

def build_correlation_matrix(params: list[VolumetricParam], pairs: dict) -> np.ndarray:
    """
    Build a correlation matrix for the volumetric parameters.

    Parameters
    ----------
    params : list of VolumetricParam
        Ordered list of parameters (defines matrix indices).
    pairs : dict
        Pairwise correlation coefficients. Keys are tuples of parameter names.
        Example: {('porosity', 'net_pay'): 0.6, ('area', 'net_pay'): 0.3}

    Returns
    -------
    corr : np.ndarray, shape (n_params, n_params)
        Symmetric positive-definite correlation matrix.

    Raises
    ------
    ValueError
        If the resulting matrix is not positive definite.
    """
    n = len(params)
    name_to_idx = {p.name: i for i, p in enumerate(params)}
    corr = np.eye(n)

    for (name1, name2), rho in pairs.items():
        if name1 not in name_to_idx or name2 not in name_to_idx:
            raise ValueError(f"Parameter names in pairs must match param names: {name1}, {name2}")
        i, j = name_to_idx[name1], name_to_idx[name2]
        corr[i, j] = rho
        corr[j, i] = rho

    # Check positive definiteness via Cholesky decomposition
    try:
        np.linalg.cholesky(corr)
    except np.linalg.LinAlgError:
        raise ValueError(
            "Correlation matrix is not positive definite. "
            "Check that correlations are physically consistent."
        )

    return corr


# ---------------------------------------------------------------------------
# Results container
# ---------------------------------------------------------------------------

@dataclass
class VolumetricResult:
    """
    Output from a probabilistic volumetric calculation.

    Attributes
    ----------
    stoiip_samples : np.ndarray
        Full distribution of STOIIP samples (MMstb).
    p10, p50, p90 : float
        Percentile estimates (MMstb). P10=optimistic, P90=pessimistic.
    mean, std : float
        Mean and standard deviation (MMstb).
    param_samples : dict
        Raw samples for each input parameter {name: np.ndarray}.
    tornado : dict
        Tornado sensitivity results. See tornado_sensitivity().
    n_samples : int
        Number of Monte Carlo iterations used.
    """
    stoiip_samples: np.ndarray
    p10: float
    p50: float
    p90: float
    mean: float
    std: float
    param_samples: dict
    n_samples: int
    tornado: Optional[dict] = None


# ---------------------------------------------------------------------------
# Main Monte Carlo engine
# ---------------------------------------------------------------------------

class VolumetricMC:
    """
    Probabilistic STOIIP / GIIP estimation via correlated Monte Carlo.

    Parameters
    ----------
    area : VolumetricParam
        Reservoir area (acres).
    net_pay : VolumetricParam
        Net pay thickness (ft). If NTG is provided separately, this is gross.
    porosity : VolumetricParam
        Effective porosity (fraction).
    water_sat : VolumetricParam
        Initial water saturation (fraction).
    fvf : VolumetricParam
        Formation volume factor Boi (RB/STB for oil, RB/scf for gas).
    ntg : VolumetricParam or None
        Net-to-gross ratio (fraction). If None, net_pay is used directly.
    rf : VolumetricParam or None
        Recovery factor (fraction). If provided, recoverable volumes computed.
    fluid : str
        'oil' or 'gas'. Changes the unit conversion constant.
    correlation_pairs : dict
        Pairwise correlations between parameters. See build_correlation_matrix().
    n_samples : int
        Number of Monte Carlo iterations. 10,000+ recommended.
    seed : int or None
        Master random seed for reproducibility.
    """

    # Unit conversion constants
    ACRE_FT_TO_BBL = 7758.0         # 1 acre-ft = 7758 STB
    ACRE_FT_TO_MSCF = 43_560.0      # 1 acre-ft = 43,560 scf → divide by 1000 for Mscf

    def __init__(
        self,
        area: VolumetricParam,
        net_pay: VolumetricParam,
        porosity: VolumetricParam,
        water_sat: VolumetricParam,
        fvf: VolumetricParam,
        ntg: Optional[VolumetricParam] = None,
        rf: Optional[VolumetricParam] = None,
        fluid: str = "oil",
        correlation_pairs: Optional[dict] = None,
        n_samples: int = 50_000,
        seed: int = 42,
    ):
        self.params = {
            "area": area,
            "net_pay": net_pay,
            "porosity": porosity,
            "water_sat": water_sat,
            "fvf": fvf,
        }
        if ntg is not None:
            self.params["ntg"] = ntg
        if rf is not None:
            self.params["rf"] = rf

        self.fluid = fluid.lower()
        self.correlation_pairs = correlation_pairs or {}
        self.n_samples = n_samples
        self.seed = seed

        if self.fluid not in ("oil", "gas"):
            raise ValueError("fluid must be 'oil' or 'gas'")

    def _sample_correlated(self) -> dict[str, np.ndarray]:
        """
        Draw correlated samples using the Gaussian copula approach:

        1. Build correlation matrix R for all parameters.
        2. Cholesky-decompose R = L @ L.T
        3. Draw Z ~ N(0, I) (independent standard normals)
        4. Compute correlated normals: Z_corr = L @ Z
        5. Transform each marginal using the parameter's own distribution.

        This preserves the marginal distributions while introducing
        the specified rank correlations between parameters.
        """
        param_list = list(self.params.values())
        n_params = len(param_list)

        if self.correlation_pairs:
            corr = build_correlation_matrix(
                list(self.params.values()), self.correlation_pairs
            )
            L = np.linalg.cholesky(corr)
        else:
            L = np.eye(n_params)

        rng = np.random.default_rng(self.seed)
        Z = rng.standard_normal((n_params, self.n_samples))
        Z_corr = L @ Z  # shape: (n_params, n_samples)

        samples = {}
        for i, (name, param) in enumerate(self.params.items()):
            samples[name] = param.sample_standard_normal(Z_corr[i])

        return samples

    def _stoiip_from_samples(self, s: dict) -> np.ndarray:
        """
        Compute STOIIP (MMstb) or GIIP (Bscf) from parameter sample arrays.
        """
        area = s["area"]
        h = s["net_pay"]
        ntg = s.get("ntg", np.ones(self.n_samples))
        phi = s["porosity"]
        sw = s["water_sat"]
        boi = s["fvf"]

        net_h = h * ntg

        if self.fluid == "oil":
            stoiip_bbl = self.ACRE_FT_TO_BBL * area * net_h * phi * (1.0 - sw) / boi
            return stoiip_bbl / 1e6  # convert to MMstb

        else:  # gas
            giip_scf = self.ACRE_FT_TO_MSCF * 1000 * area * net_h * phi * (1.0 - sw) / boi
            return giip_scf / 1e9  # convert to Bscf

    def run(self) -> VolumetricResult:
        """
        Execute the Monte Carlo simulation.

        Returns
        -------
        VolumetricResult
        """
        samples = self._sample_correlated()
        stoiip = self._stoiip_from_samples(samples)

        if "rf" in samples:
            stoiip = stoiip * samples["rf"]

        p10 = np.percentile(stoiip, 90)  # petroleum convention
        p50 = np.percentile(stoiip, 50)
        p90 = np.percentile(stoiip, 10)

        tornado = self._tornado_sensitivity(samples)

        return VolumetricResult(
            stoiip_samples=stoiip,
            p10=p10,
            p50=p50,
            p90=p90,
            mean=np.mean(stoiip),
            std=np.std(stoiip),
            param_samples=samples,
            n_samples=self.n_samples,
            tornado=tornado,
        )

    def _tornado_sensitivity(self, base_samples: dict) -> dict:
        """
        One-at-a-time tornado sensitivity analysis.

        For each parameter, fix all others at their P50 and vary
        the parameter from its P10 to P90. The swing in STOIIP
        is the tornado bar width.

        Returns
        -------
        dict with keys = param names, values = (stoiip_at_p90, stoiip_at_p10)
        i.e. pessimistic and optimistic STOIIP for each parameter swing.
        """
        # P50 baseline (fix everything at median)
        p50_samples = {
            name: np.full(self.n_samples, param.p50)
            for name, param in self.params.items()
        }
        stoiip_base = np.median(self._stoiip_from_samples(p50_samples))

        tornado = {}
        for vary_name, vary_param in self.params.items():
            # Low swing (P90 input = pessimistic)
            s_low = {**p50_samples}
            s_low[vary_name] = np.full(self.n_samples, vary_param.p90)
            stoiip_low = np.median(self._stoiip_from_samples(s_low))

            # High swing (P10 input = optimistic)
            s_high = {**p50_samples}
            s_high[vary_name] = np.full(self.n_samples, vary_param.p10)
            stoiip_high = np.median(self._stoiip_from_samples(s_high))

            tornado[vary_name] = {
                "p90_case": stoiip_low,
                "p10_case": stoiip_high,
                "swing": stoiip_high - stoiip_low,
                "unit": vary_param.unit,
            }

        return dict(
            sorted(tornado.items(), key=lambda x: -x[1]["swing"])
        )


# ---------------------------------------------------------------------------
# Example — synthetic North Sea Jurassic sandstone
# ---------------------------------------------------------------------------

def example_north_sea_jurassic() -> VolumetricMC:
    """
    Probabilistic STOIIP for a synthetic North Sea Jurassic sandstone.

    Geological uncertainty ranges are typical of a UKCS appraisal asset.

    Returns
    -------
    VolumetricMC instance ready to run.
    """
    area = VolumetricParam(
        name="area", dist="lognormal",
        p10=4_200, p50=6_500, p90=9_800,
        unit="acres"
    )
    net_pay = VolumetricParam(
        name="net_pay", dist="lognormal",
        p10=55, p50=85, p90=130,
        unit="ft"
    )
    ntg = VolumetricParam(
        name="ntg", dist="triangular",
        p10=0.55, p50=0.72, p90=0.88,
        unit="fraction"
    )
    porosity = VolumetricParam(
        name="porosity", dist="normal",
        p10=0.18, p50=0.22, p90=0.27,
        unit="fraction"
    )
    water_sat = VolumetricParam(
        name="water_sat", dist="normal",
        p10=0.16, p50=0.22, p90=0.30,
        unit="fraction"
    )
    fvf = VolumetricParam(
        name="fvf", dist="normal",
        p10=1.28, p50=1.35, p90=1.42,
        unit="RB/STB"
    )
    rf = VolumetricParam(
        name="rf", dist="triangular",
        p10=0.28, p50=0.38, p90=0.48,
        unit="fraction"
    )

    # Geologically motivated correlations:
    # porosity and net_pay tend to be positively correlated in layered sands
    # water_sat and porosity tend to be negatively correlated (J-function)
    correlation_pairs = {
        ("porosity", "net_pay"): 0.55,
        ("porosity", "ntg"): 0.40,
        ("water_sat", "porosity"): -0.50,
    }

    return VolumetricMC(
        area=area,
        net_pay=net_pay,
        porosity=porosity,
        water_sat=water_sat,
        fvf=fvf,
        ntg=ntg,
        rf=rf,
        fluid="oil",
        correlation_pairs=correlation_pairs,
        n_samples=50_000,
        seed=42,
    )
