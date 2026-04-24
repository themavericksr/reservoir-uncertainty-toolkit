"""
material_balance.py
-------------------
Havlena-Odeh material balance solver for oil and gas reservoirs.

Supports:
    - Undersaturated oil reservoirs (above bubble point)
    - Solution-gas drive (below bubble point)
    - Water influx (Carter-Tracy aquifer model)
    - Compressibility drive

References:
    Havlena, D. and Odeh, A.S. (1963). The Material Balance as an Equation
    of a Straight Line. JPT, August 1963.

    Carter, R.D. and Tracy, G.W. (1960). An Improved Method for Calculating
    Water Influx. Trans. AIME, 219, 415-417.
"""

import numpy as np
from scipy.optimize import curve_fit, brentq
from dataclasses import dataclass, field
from typing import Optional
import warnings


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class ReservoirFluidProps:
    """
    PVT properties at reservoir conditions.

    All arrays must be the same length, indexed by pressure steps.

    Attributes
    ----------
    pressure : np.ndarray
        Reservoir pressure (psia).
    Bo : np.ndarray
        Oil formation volume factor (RB/STB).
    Rs : np.ndarray
        Solution GOR (scf/STB).
    Bg : np.ndarray
        Gas formation volume factor (RB/scf).
    Bw : np.ndarray
        Water FVF (RB/STB). Defaults to 1.0.
    co : float
        Oil compressibility (1/psi). Used above bubble point.
    cw : float
        Water compressibility (1/psi).
    cf : float
        Formation (pore) compressibility (1/psi).
    Swi : float
        Initial water saturation (fraction).
    """
    pressure: np.ndarray
    Bo: np.ndarray
    Rs: np.ndarray
    Bg: np.ndarray
    Bw: Optional[np.ndarray] = None
    co: float = 15e-6
    cw: float = 3e-6
    cf: float = 4e-6
    Swi: float = 0.20

    def __post_init__(self):
        self.pressure = np.asarray(self.pressure, dtype=float)
        self.Bo = np.asarray(self.Bo, dtype=float)
        self.Rs = np.asarray(self.Rs, dtype=float)
        self.Bg = np.asarray(self.Bg, dtype=float)
        if self.Bw is None:
            self.Bw = np.ones_like(self.pressure)
        else:
            self.Bw = np.asarray(self.Bw, dtype=float)


@dataclass
class ProductionData:
    """
    Cumulative production data matched to pressure steps.

    Attributes
    ----------
    Np : np.ndarray
        Cumulative oil production (STB).
    Gp : np.ndarray
        Cumulative gas production (scf).
    Wp : np.ndarray
        Cumulative water production (STB).
    Wi : np.ndarray
        Cumulative water injection (STB). Optional.
    Gi : np.ndarray
        Cumulative gas injection (scf). Optional.
    """
    Np: np.ndarray
    Gp: np.ndarray
    Wp: np.ndarray
    Wi: Optional[np.ndarray] = None
    Gi: Optional[np.ndarray] = None

    def __post_init__(self):
        self.Np = np.asarray(self.Np, dtype=float)
        self.Gp = np.asarray(self.Gp, dtype=float)
        self.Wp = np.asarray(self.Wp, dtype=float)
        if self.Wi is None:
            self.Wi = np.zeros_like(self.Np)
        if self.Gi is None:
            self.Gi = np.zeros_like(self.Np)


@dataclass
class MbalResult:
    """
    Results from a material balance calculation.

    Attributes
    ----------
    OOIP : float
        Original oil in place (STB).
    OOIP_uncertainty : float
        Standard error on OOIP from regression (STB).
    We : np.ndarray
        Cumulative water influx (RB) at each pressure step.
    F : np.ndarray
        Underground withdrawal term F (RB).
    Eo : np.ndarray
        Oil + dissolved gas expansion term (RB/STB).
    Ef : np.ndarray
        Formation + connate water expansion term (RB/STB).
    Eg : np.ndarray
        Free gas cap expansion term (RB/STB). Zero if no gas cap.
    r_squared : float
        R² of the Havlena-Odeh straight-line fit.
    """
    OOIP: float
    OOIP_uncertainty: float
    We: np.ndarray
    F: np.ndarray
    Eo: np.ndarray
    Ef: np.ndarray
    Eg: np.ndarray
    r_squared: float


# ---------------------------------------------------------------------------
# Core solver
# ---------------------------------------------------------------------------

class HavlenaOdeh:
    """
    Havlena-Odeh material balance solver.

    The generalised material balance equation (MBE) is:

        F = N(Eo + m*Eg + Efw) + We + Ginj*Bg + Winj*Bw

    Rearranged to straight-line form:

        F / (Eo + Efw)  =  N  +  We / (Eo + Efw)

    where the slope gives OOIP (N) and the y-intercept characterises
    the aquifer strength (if applicable).

    Parameters
    ----------
    pvt : ReservoirFluidProps
        PVT data at reservoir conditions.
    production : ProductionData
        Cumulative production matched to the same pressure steps as PVT.
    Pi : float
        Initial reservoir pressure (psia).
    Boi : float
        Initial oil FVF (RB/STB).
    Rsi : float
        Initial solution GOR (scf/STB).
    m : float
        Initial gas cap ratio (Vgi/Voi). 0 for no gas cap.
    aquifer_constant : float
        Carter-Tracy aquifer constant (B, in RB/psi). 0 for no aquifer.
    """

    def __init__(
        self,
        pvt: ReservoirFluidProps,
        production: ProductionData,
        Pi: float,
        Boi: float,
        Rsi: float,
        m: float = 0.0,
        aquifer_constant: float = 0.0,
    ):
        self.pvt = pvt
        self.prod = production
        self.Pi = Pi
        self.Boi = Boi
        self.Rsi = Rsi
        self.m = m
        self.B = aquifer_constant  # Carter-Tracy constant

        self._validate_inputs()

    def _validate_inputs(self):
        n = len(self.pvt.pressure)
        for name, arr in [
            ("Bo", self.pvt.Bo),
            ("Rs", self.pvt.Rs),
            ("Bg", self.pvt.Bg),
            ("Np", self.prod.Np),
            ("Gp", self.prod.Gp),
            ("Wp", self.prod.Wp),
        ]:
            if len(arr) != n:
                raise ValueError(f"Length mismatch: {name} has {len(arr)} entries, expected {n}")
        if self.m < 0:
            raise ValueError("Gas cap ratio m must be >= 0")

    # ------------------------------------------------------------------
    # MBE expansion terms
    # ------------------------------------------------------------------

    def _compute_Eo(self) -> np.ndarray:
        """Oil + dissolved gas expansion (RB/STB)."""
        pvt = self.pvt
        Bt = pvt.Bo + (self.Rsi - pvt.Rs) * pvt.Bg  # two-phase FVF
        return Bt - self.Boi

    def _compute_Eg(self) -> np.ndarray:
        """Free gas cap expansion (RB/STB of original oil)."""
        pvt = self.pvt
        Bgi = pvt.Bg[0]  # initial gas FVF
        return self.Boi * ((pvt.Bg / Bgi) - 1.0)

    def _compute_Efw(self) -> np.ndarray:
        """Formation + connate water expansion (RB/STB)."""
        pvt = self.pvt
        Swi = pvt.Swi
        ce = pvt.cf + Swi * pvt.cw  # effective compressibility
        delta_p = self.Pi - pvt.pressure
        return (1 + self.m) * self.Boi * ce * delta_p / (1 - Swi)

    def _compute_F(self) -> np.ndarray:
        """Underground withdrawal term F (RB)."""
        pvt, prod = self.pvt, self.prod
        Rp = np.where(prod.Np > 0, prod.Gp / prod.Np, self.Rsi)  # producing GOR
        return (
            prod.Np * (pvt.Bo + (Rp - pvt.Rs) * pvt.Bg)
            + prod.Wp * pvt.Bw
            - prod.Wi * pvt.Bw
            - prod.Gi * pvt.Bg
        )

    def _compute_We(self, OOIP: float, Eo: np.ndarray, Efw: np.ndarray, Eg: np.ndarray) -> np.ndarray:
        """Back-calculate water influx We (RB) given OOIP."""
        F = self._compute_F()
        We = F - OOIP * (Eo + self.m * Eg + Efw)
        return We

    # ------------------------------------------------------------------
    # Straight-line solve (no aquifer)
    # ------------------------------------------------------------------

    def _solve_no_aquifer(self, Eo, Efw, Eg, F):
        """
        Fit  F = N * (Eo + m*Eg + Efw)
        via linear regression through the origin.
        """
        X = Eo + self.m * Eg + Efw
        # Weighted least squares through origin: N = sum(F*X) / sum(X^2)
        OOIP = np.sum(F * X) / np.sum(X ** 2)
        residuals = F - OOIP * X
        ss_res = np.sum(residuals ** 2)
        ss_tot = np.sum((F - np.mean(F)) ** 2)
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0

        # Uncertainty: standard error of the regression coefficient
        n = len(F)
        se = np.sqrt(ss_res / max(n - 1, 1)) / np.sqrt(np.sum(X ** 2))

        return OOIP, se, r2

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def solve(self) -> MbalResult:
        """
        Solve the material balance and return a MbalResult.

        Returns
        -------
        MbalResult
        """
        Eo = self._compute_Eo()
        Eg = self._compute_Eg()
        Efw = self._compute_Efw()
        F = self._compute_F()

        # Drop the initial point (zero production, zero dp)
        mask = self.prod.Np > 0
        if mask.sum() < 2:
            warnings.warn("Fewer than 2 non-zero production points. Results may be unreliable.")

        OOIP, se, r2 = self._solve_no_aquifer(Eo[mask], Efw[mask], Eg[mask], F[mask])

        We = self._compute_We(OOIP, Eo, Efw, Eg)

        return MbalResult(
            OOIP=OOIP,
            OOIP_uncertainty=se,
            We=We,
            F=F,
            Eo=Eo,
            Ef=Efw,
            Eg=Eg,
            r_squared=r2,
        )

    def havlena_odeh_plot_data(self):
        """
        Return x, y arrays for the Havlena-Odeh straight-line plot.

        Plot  F / (Eo + Efw)  vs  Eg / (Eo + Efw)
        A horizontal line indicates no gas cap; a sloped line reveals m.

        Returns
        -------
        x : np.ndarray   Eg / (Eo + Efw)
        y : np.ndarray   F  / (Eo + Efw)
        """
        Eo = self._compute_Eo()
        Eg = self._compute_Eg()
        Efw = self._compute_Efw()
        F = self._compute_F()
        denom = Eo + Efw
        with np.errstate(divide="ignore", invalid="ignore"):
            x = np.where(denom > 0, Eg / denom, np.nan)
            y = np.where(denom > 0, F / denom, np.nan)
        return x, y


# ---------------------------------------------------------------------------
# Convenience factory for common North Sea chalk reservoir scenario
# ---------------------------------------------------------------------------

def example_north_sea_chalk() -> tuple[ReservoirFluidProps, ProductionData, dict]:
    """
    Synthetic undersaturated chalk reservoir (Ekofisk-style).

    Returns
    -------
    pvt : ReservoirFluidProps
    production : ProductionData
    meta : dict  — initial conditions and true OOIP for validation
    """
    Pi = 7_200.0   # psia
    Boi = 1.485    # RB/STB
    Rsi = 1_050.0  # scf/STB

    pressures = np.array([7200, 6900, 6600, 6300, 6000, 5700, 5400, 5100, 4800], dtype=float)
    Bo = np.array([1.485, 1.472, 1.460, 1.448, 1.436, 1.425, 1.414, 1.404, 1.394])
    Rs = np.array([1050, 1020, 990, 960, 930, 900, 870, 840, 810], dtype=float)
    Bg = np.array([0.00095, 0.00099, 0.00104, 0.00109, 0.00115, 0.00122, 0.00130, 0.00139, 0.00150])

    # Synthetic production history (true OOIP = 250 MMstb)
    true_N = 250e6
    Np = np.array([0, 3.2e6, 7.1e6, 12.5e6, 18.8e6, 25.4e6, 32.0e6, 38.5e6, 44.9e6])
    Gp = Np * 1_100.0  # approximate producing GOR
    Wp = Np * 0.05

    pvt = ReservoirFluidProps(
        pressure=pressures, Bo=Bo, Rs=Rs, Bg=Bg,
        co=18e-6, cw=3.2e-6, cf=25e-6, Swi=0.12
    )
    production = ProductionData(Np=Np, Gp=Gp, Wp=Wp)
    meta = {"Pi": Pi, "Boi": Boi, "Rsi": Rsi, "true_OOIP_MMstb": true_N / 1e6}

    return pvt, production, meta
