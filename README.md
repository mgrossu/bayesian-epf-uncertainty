
README
 · MD
# Layers of Uncertainty in Bayesian Electricity Price Forecasting: code
 
Code for the BSc thesis *Layers of Uncertainty in Bayesian Electricity Price Forecasting*.
Four layers of predictive uncertainty are built on one conjugate Normal-Inverse-Gamma
(NIG) Bayesian linear regression, where everything is available in closed form
(numpy/scipy only, no sampling):
 
1. **L1** point forecast (the posterior mean, close to least squares for the broad prior)
2. **L2** plug-in Gaussian predictive distribution (parameters treated as known)
3. **L3** Student-t posterior predictive of a single model (adds parameter uncertainty)
4. **L4** evidence-weighted, tempered Bayesian model average of several models
   (adds model uncertainty)
 
All results in the thesis are produced by the scripts below.
 
## Setup
 
```
pip install -r requirements.txt     # tested with Python 3.13; matplotlib >= 3.7 is required
```
 
## Reproduce the results
 
```
# synthetic data with known truth (Chapter 2)         -> results_synth/
python run_synthetic.py
python make_tables.py results_synth
 
# real data, Germany, hour 18 (Chapter 3)             -> results_real/
python run_real.py --csv data/DE.csv
python make_tables.py results_real
python checks_real.py data/DE.csv                     # numbers quoted in the text
 
# prior-broadness study (Appendix B)                  -> results_prior/
python prior_study.py --csv data/DE.csv
```
 
Defaults: seed 7, 1200 synthetic steps, hour 18, Lasso feature ranking, nested models with
2, 4, 7 and 11 features, prior precision `lam0 = 0.01`, `a0 = b0 = 1`. Options are listed
in the docstring at the top of each script (`--hour`, `--selector`, `--sizes`, `--lam0`,
`--outdir`, `--seed`, `--n`). Each run prints its settings and writes tables, figures (PDF and PNG) and
CSV files to its output folder.
 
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
 
Note that the load forecast column of the German file refers to the Amprion control area.
 
## Protocol
 
* Chronological split: 80 % training and validation, 20 % test.
* Feature ranking (Lasso path), window length, tempering parameter `eta` and the single
  model for the layer comparison are chosen on the validation part only.
* The test part is used once, with the settings frozen.
* Features are standardised within each estimation window.
 
## Files
 
| File | Content |
|---|---|
| `epf_core.py` | NIG posterior, log evidence, predictive distributions, tempered weights, mixture cdf/quantiles |
| `epf_forecast.py` | rolling-origin forecasting, mixture score, mean, intervals, PIT, summaries |
| `epf_pipeline.py` | shared pipeline: tuning on validation, one test run, tables and figures |
| `epf_style.py` | one plotting style; figures are drawn at final size and saved as vector PDF (used in the thesis) and PNG |
| `epf_data.py`, `epf_select.py` | loading one delivery hour, chronological split, feature ranking, nested models |
| `epf_synth.py` | synthetic data generator (mixture of models with changing weights and noise) |
| `run_synthetic.py`, `run_real.py` | entry points for the two studies |
| `make_tables.py` | LaTeX tables from the result CSV files |
| `checks_real.py` | evidence gap, weight collapse, between-model variance share, PIT bins, persistence benchmark |
| `prior_study.py` | repeats the real-data pipeline for several prior precisions |
 
Everything is deterministic given the seed and the data file.