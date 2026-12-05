# Revision experiments and analyses (November 2026)

These files were added for the revised version of the paper (MLST-106266, major revision). Everything
listed in the original README still applies; this file covers only what is new. Figure and table
numbers refer to the revised paper.

## New experiments (`code/kan_revision.py`)

| Stage | What it does | Jobs | Paper |
| --- | --- | --- | --- |
| `transfer` | KAN (LBFGS) and parameter-matched MLP (AdamW) trained on the same data and initialisation with clean labels and with noise σ = 0.1, 0.4; eight functions, N ∈ {100, 300, 1000, 3000}, G ∈ {3, 5, 10, 20, 50}, 3 seeds | 432 | figures 1, 3; table 3 |
| `optim` | KANs trained with AdamW and MLPs with LBFGS on the same configurations (four functions, G ∈ {3, 10, 50}) | 132 | figure 6; table 4 |
| `depth` | KANs with 1, 2 and 3 hidden layers of width 5 (four functions, G ∈ {3, 10, 50}) | 396 | figure 7; table 5 |
| `gridext` | Grid extension recorded after every LBFGS step, three arms (extension, extension with early-stopped stages, from scratch); damped sine and J0(20x) | 36 | figures 8, 9 |

```bash
cd code
python kan_revision.py --stage smoke --workers 4      # a few minutes, checks the installation
python kan_revision.py --stage transfer --workers 10  # about 3 h with 10 workers
python kan_revision.py --stage gridext --workers 10   # about 1 h
python kan_revision.py --stage optim --workers 10     # about 2 h
python kan_revision.py --stage depth --workers 10     # about 6 h
```

The runs for the paper used PyTorch 2.6.0 and pykan 0.2.8 on an AMD Ryzen 5 5600 (10 workers). Each stage
writes `revision_<stage>.jsonl`, one line per job, and resumes where it stopped. Raw results are in
`results/raw/revision_*.jsonl.gz` (`python unpack_results.py` decompresses them).

## New analyses

```bash
cd code
# noise transfer (figures 1 and 3, table 3), optimisers (figure 6, table 4), depth (figure 7, table 5),
# step-by-step grid extension (figures 8 and 9)
python kan_revision_analyze.py transfer revision_transfer.jsonl --out analysis_transfer
python kan_revision_analyze.py optim revision_optim.jsonl --transfer revision_transfer.jsonl --out analysis_optim
python kan_revision_analyze.py depth revision_depth.jsonl --out analysis_depth
python kan_revision_analyze.py gridext revision_gridext.jsonl --out analysis_gridext

# one threshold rule for every threshold in the paper (absorption thresholds of table 3)
python kan_thresholds.py analysis/runs.csv --out thresholds.txt
# efficient-kan and measured-data thresholds with the same rule (sections 4.9 and 6.1)
python kan_revision_numbers.py --effkan followup_analysis/effkan_runs.csv --realdata realdata_analysis/realdata_runs.csv

# symbolic accuracy (R^2 computed directly) and formula recovery (structure check): table 7, figure 10
python kan_symbolic_recheck.py followup_h3.jsonl --out symbolic_recheck.csv --fig figures

# measured data per dataset with absolute errors: figure 12
python kan_realdata_figures.py realdata_analysis/realdata_runs.csv --out figures
```

The outputs used in the paper are in `results/tables/revision/`.

### The single threshold rule

Cells in which the KAN fits the clean function (median clean test RMSE < 0.1) at σ ≥ 0.1, the same cells for
KANs and MLPs; per-cell medians over seeds; four logarithmic N/P bins per decade; the first N/P at which the
binned median reaches the level, by log-linear interpolation between geometric bin centres; 95% intervals
from 2000 bootstrap resamples of whole functions (datasets for measured data).

### Noise transfer

For each configuration, the noisy-label and clean-label trainings share the data draw and the
initialisation, and the label noise is drawn last from the random stream, so the two training sets differ
only by the noise ε. With Δ the difference between the two trained predictions on the training points,
β = Σ Δᵢ εᵢ / Σ εᵢ². For these fits β ≈ 1 − A², where A is the noise absorption of the original sweep.
