# Layers of Uncertainty in Bayesian Electricity Price Forecasting: code

Code for the BSc thesis *Layers of Uncertainty in Bayesian Electricity Price Forecasting*.
Four layers of predictive uncertainty are built on one conjugate Normal-Inverse-Gamma
(NIG) Bayesian linear regression. Each model's posterior, predictive distribution and
evidence are available in closed form. Mixture quantiles use numerical root finding.
The posterior draws in Figure 2 illustrate the theory and do not enter forecasting.

1. **L1** point forecast (the posterior mean, close to least squares for the broad prior)
2. **L2** plug-in Gaussian predictive distribution (parameters treated as known)
3. **L3** Student-t posterior predictive of a single model (adds parameter uncertainty)
4. **L4** evidence-weighted, tempered Bayesian model average of several models
   (adds model uncertainty)

## Setup

Use Python 3.13 (tested with 3.13.15). From the project directory:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The synthetic study needs no external data. For Chapter 3 and Appendix B, see **Data** below.

## Reproduce the results

These commands overwrite files in the named output directories. To preserve the saved
results, pass `--outdir` to each experiment and give that directory to `make_tables.py`.

```sh
# synthetic data with known truth (Chapter 2)         -> results_synth/
python run_synthetic.py
python make_tables.py results_synth

# real data, Germany, hour 18 (Chapter 3)             -> results_real/
python run_real.py --csv data/DE.csv
python make_tables.py results_real
python checks_real.py data/DE.csv                     # numbers quoted in the text

# prior-broadness study (Appendix B)                  -> results_prior/
python prior_study.py --csv data/DE.csv
python make_tables.py results_prior
```

Defaults: seed 7, 1200 synthetic steps, hour 18, Lasso feature ranking, nested models with
2, 4, 7 and 11 features, prior precision `lam0 = 0.01`, `a0 = b0 = 1`. Run each script
with `--help` for options. The synthetic generating weights use steps 0 through 1199.

## LaTeX tables

`make_tables.py` reads the saved results without fitting any models. It writes `tabular`
fragments, leaving the captions and labels to the thesis document.

| Thesis tables | Output |
|---|---|
| 2 and 3 | `results_synth/table_layers.tex`, `results_synth/table_window_eta.tex` |
| 4 and 5 | `results_real/table_layers.tex`, `results_real/table_window_eta.tex` |
| 6 | `results_prior/table_prior.tex` |

Load `booktabs` in the preamble. For wide tables, also load `graphicx` and use, for example:

```tex
\begin{table}
  \centering
  \resizebox{\linewidth}{!}{\input{results_prior/table_prior.tex}}
  \caption{Prior sensitivity on the German test period, hour 18.}
\end{table}
```

## Data

`DE.csv` is the German day-ahead data of the open-access EPF benchmark of Lago et al.
(2021). It is not included in this repository. Download it from Zenodo,
<https://doi.org/10.5281/zenodo.4624805> (record "Open-access benchmark dataset for
day-ahead electricity prices", licence listed as "Other (Open)"), and place it in the
`data/` folder as `data/DE.csv`. The same data is in
the EPF toolbox, <https://github.com/jeslago/epftoolbox>.

Reference: J. Lago, G. Marcjasz, B. De Schutter, R. Weron, *Forecasting day-ahead
electricity prices: A review of state-of-the-art algorithms, best practices and an
open-access benchmark*, Applied Energy 293 (2021) 116983.

The load forecast covers Amprion. The wind and solar forecast covers Amprion, TenneT
and 50Hertz. Neither is a national total.

## Protocol

* Chronological split: 80 % training and validation, 20 % test.
* The German feature ranking uses the full training and validation period. This overlap
  can make validation scores optimistic, but test observations are excluded from ranking.
* Validation LPS selects the window and `eta`, then the single model within that window.
  Equal weights (`eta=0`) are included in the grid. Appendix B repeats selection for each prior.
* The main choices stay fixed during test evaluation. The full preset grid is reported
  for comparison, without retuning on test scores.
* Each rolling-origin forecast uses only earlier observations to fit the model and
  standardise predictors and target.

## Files

| File | Content |
|---|---|
| `epf_core.py` | NIG posterior, log evidence, predictive distributions, tempered weights, mixture cdf/quantiles |
| `epf_forecast.py` | rolling-origin forecasting, mixture score, mean, intervals, PIT, summaries |
| `epf_pipeline.py` | shared pipeline: validation, test-grid reporting, tables and figures |
| `epf_style.py` | one plotting style; figures are drawn at final size and saved as vector PDF (used in the thesis) and PNG |
| `epf_data.py`, `epf_select.py` | loading one delivery hour, chronological split, feature ranking, nested models |
| `epf_synth.py` | synthetic data generator (mixture of models with changing weights and noise) |
| `run_synthetic.py`, `run_real.py` | entry points for the two studies |
| `make_tables.py` | LaTeX tables from the result CSV files |
| `checks_real.py` | evidence gap, weight collapse, between-model variance share, PIT bins, persistence benchmark |
| `prior_study.py` | repeats the real-data pipeline for several prior precisions |

## Reproducibility notes

The pinned environment reproduces Tables 2–6 at the precision printed in the thesis.
The default settings select rolling 40, `eta=0.1`, M1 for the synthetic study and
rolling 91, `eta=0.1`, top7 for Germany and all three priors.

The saved thesis figures use Matplotlib 3.11.2 with Inter for regular text. The tested
requirements pin 3.11.1 and the code uses the local Matplotlib text font. Font availability,
rendering versions and PDF metadata can affect appearance or file bytes. The regenerated
Figure 4 title uses the Greek η as in the thesis, rather than the older saved plot's `eta`.
