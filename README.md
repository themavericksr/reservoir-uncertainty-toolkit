# reservoir-uncertainty-toolkit

**Probabilistic reservoir engineering tools for uncertainty-aware subsurface analysis.**

Three production-ready modules for the core workflows that sit at the intersection of classical reservoir engineering and modern computational methods.

---

## What this does

| Module | Method | Output |
|---|---|---|
| `material_balance` | Havlena-Odeh least-squares MBE solver | OOIP ± uncertainty, aquifer influx |
| `decline_curve` | Arps DCA + Bayesian MCMC (Metropolis-Hastings) | EUR P10/P50/P90 posterior |
| `volumetrics` | Correlated Monte Carlo via Gaussian copula | STOIIP distribution + tornado sensitivity |

All outputs follow **petroleum industry P10/P50/P90 conventions** and are designed to be consumed directly by asset team decision-making workflows.

---

## Quick start

```bash
git clone https://github.com/yourusername/reservoir-uncertainty-toolkit
cd reservoir-uncertainty-toolkit
pip install -r requirements.txt
jupyter notebook notebooks/demo.ipynb
```

---

## Example outputs

### 1. Material balance — Havlena-Odeh diagnostic

```python
from reservoir_toolkit import HavlenaOdeh, example_north_sea_chalk
from reservoir_toolkit import plot_havlena_odeh

pvt, production, meta = example_north_sea_chalk()

solver = HavlenaOdeh(pvt, production, Pi=meta['Pi'], Boi=meta['Boi'], Rsi=meta['Rsi'])
result = solver.solve()

print(f"OOIP = {result.OOIP/1e6:.1f} MMstb  (R² = {result.r_squared:.4f})")
# >> OOIP = 228.9 MMstb  (R² = 0.9963)

fig = plot_havlena_odeh(result, pressures=pvt.pressure)
```

The Havlena-Odeh straight-line plot provides a diagnostic check on OOIP consistency and drive mechanism identification — a horizontal line confirms the energy balance is correctly characterised.

### 2. Decline curve analysis — Bayesian EUR uncertainty

```python
from reservoir_toolkit import DCAnalysis, DCAPriors, example_ukcs_producer
from reservoir_toolkit import plot_dca

time, rate = example_ukcs_producer()

analyser = DCAnalysis(time, rate, model='hyperbolic')
result = analyser.fit_bayesian(priors=DCAPriors(), n_samples=4000, forecast_years=20)

print(f"EUR  P10={result.EUR_p10/1e6:.1f}  P50={result.EUR_p50/1e6:.1f}  P90={result.EUR_p90/1e6:.1f}  MMstb")
fig = plot_dca(time, rate, result)
```

The Bayesian approach (Metropolis-Hastings MCMC) recovers the full posterior distribution over Arps parameters, propagating parameter uncertainty into an honest EUR distribution — rather than a single best-estimate that implies false precision.

### 3. Volumetric estimation — correlated Monte Carlo

```python
from reservoir_toolkit import example_north_sea_jurassic
from reservoir_toolkit import plot_stoiip_distribution, plot_tornado

mc = example_north_sea_jurassic()  # Jurassic sandstone with geological correlations
result = mc.run()

print(f"STOIIP  P10={result.p10:.0f}  P50={result.p50:.0f}  P90={result.p90:.0f}  MMstb")

fig1 = plot_stoiip_distribution(result)
fig2 = plot_tornado(result)  # shows which parameters drive most uncertainty
```

Correlation between porosity, NTG, and water saturation is handled via the **Gaussian copula** method — preserving marginal distributions while correctly encoding the geological correlation structure. Ignoring these correlations produces incorrect uncertainty ranges.

---

## Engineering notes

### Why correlated sampling matters

In Jurassic sandstone reservoirs, porosity and NTG are positively correlated (both controlled by facies) while porosity and water saturation are negatively correlated (J-function). Assuming independence:

- **Overstates** the P10–P90 spread (positive correlations compress it)
- **Understates** uncertainty where negative correlations apply
- Leads to incorrect reserve estimates and mispriced appraisal risk

This toolkit uses the **Gaussian copula**: Cholesky-decompose the correlation matrix, sample correlated standard normals, then transform each marginal to its target distribution. This is the industry-standard approach for volumetric uncertainty.

### Why Bayesian DCA over MLE alone

MLE gives you the single best-fit Arps parameters and an R² — but no honest EUR uncertainty. The Bayesian approach via Metropolis-Hastings MCMC:

- Returns a full posterior distribution over (qi, Di, b)
- Allows incorporation of prior engineering knowledge (field analogue data)
- Propagates parameter uncertainty into a P10/P50/P90 EUR range
- Reveals when the data is insufficient to constrain the b exponent (high posterior variance)

### Havlena-Odeh as a drive mechanism diagnostic

Beyond OOIP estimation, the straight-line plot is a **diagnostic tool**:

| Pattern | Interpretation |
|---|---|
| Horizontal line | Drive mechanism correctly characterised |
| Upward curve | Aquifer influx present — need Carter-Tracy model |
| Downward curve | Gas cap larger than assumed — increase m |
| Scatter | Data quality issues or reservoir compartmentalisation |

---

## Installation

```bash
pip install numpy scipy matplotlib
```

No other dependencies. The package is self-contained.

---

## Project structure

```
reservoir_toolkit/
├── material_balance.py   — Havlena-Odeh MBE solver
├── decline_curve.py      — Arps DCA + Bayesian MCMC
├── volumetrics.py        — Correlated MC STOIIP/GIIP + tornado
└── plotting.py           — Publication-quality visualisations
notebooks/
└── demo.ipynb            — Full walkthrough with all three workflows
```

---

## References

- Havlena, D. and Odeh, A.S. (1963). *The Material Balance as an Equation of a Straight Line.* JPT.
- Arps, J.J. (1945). *Analysis of Decline Curves.* Trans. AIME, 160, 228–247.
- Carter, R.D. and Tracy, G.W. (1960). *An Improved Method for Calculating Water Influx.* Trans. AIME.
- Sklar, A. (1959). *Fonctions de répartition à n dimensions et leurs marges.* (Copula theory.)
