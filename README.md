# RainBoost

Official implementation of RainBoost, introduced in **Gradient-Guided Subspace
Sampling for Regularized Newton-Style Boosting**, accepted at **AAAI 2027**.

RainBoost is a binary-classification boosting method that combines a clipped,
regularized Newton update with Adaptive Gradient-Guided Randomization (AGGR).
At each boosting round, AGGR samples a feature subspace according to its
alignment with the current loss gradient, and a weighted regression tree is
fitted on sampled rows and features.

## Method

For a sampled instance set $\mathcal I_t$, RainBoost computes the logistic-loss
gradient and Hessian

$$
g_i^{(t)} = p_i^{(t)}-y_i,
\qquad
h_i^{(t)} = p_i^{(t)}(1-p_i^{(t)}),
$$

and uses the clipped regularized Newton target

$$
r_i^{(t)}=
\operatorname{Clip}\!\left(
-\frac{g_i^{(t)}}{h_i^{(t)}+\lambda},-\Delta,\Delta
\right).
$$

AGGR scores each normalized feature by its absolute gradient alignment,
converts the scores into positive sampling rates, and uses an exponential race
to draw exactly $k$ features without replacement. The selected tree is fitted
by weighted least squares with weights $h_i^{(t)}+\lambda$.

## Repository Structure

```text
.
|-- rainboost_paper_experiments.py   # RainBoost estimator and shared utilities
|-- experiments/
|   |-- run_table1.py                # Default-setting comparison
|   |-- run_table2.py                # Tuned-baseline comparison
|   |-- run_bias_variance.py         # Bias-variance decomposition
|   |-- run_ablation.py              # Component ablations
|   |-- run_sensitivity.py           # Sample/subspace-ratio sensitivity
|   `-- run_resources.py             # Training time and peak memory
|-- results/
|   |-- table1/
|   |-- table2/
|   |-- bias_variance/
|   |-- ablation/
|   |-- sensitivity/
|   `-- resources/
|-- requirements.txt
|-- LICENSE
`-- README.md
```

## Reproducing the Paper Experiments

| Paper result | Script | Main output |
| --- | --- | --- |
| Table 1: out-of-the-box comparison | `experiments/run_table1.py` | `results/table1/summary.csv` |
| Table 2: tuned-baseline comparison | `experiments/run_table2.py` | `results/table2/summary.csv` |
| Bias-variance decomposition | `experiments/run_bias_variance.py` | `results/bias_variance/bias_variance.csv` |
| Component ablation | `experiments/run_ablation.py` | `results/ablation/ablation_table.csv` |
| Parameter sensitivity | `experiments/run_sensitivity.py` | `results/sensitivity/sensitivity.csv` |
| Runtime and memory | `experiments/run_resources.py` | `results/resources/resource_usage.csv` |

Run the complete experimental suite from the repository root:

```bash
python experiments/run_table1.py --output results/table1
python experiments/run_table2.py --output results/table2
python experiments/run_bias_variance.py --output results/bias_variance
python experiments/run_ablation.py --output results/ablation
python experiments/run_sensitivity.py --output results/sensitivity
python experiments/run_resources.py --output results/resources
```

Table 1 evaluates RainBoost and all baselines with their default settings.
Table 2 keeps RainBoost fixed and tunes the key baseline hyperparameters on
training data only. The bias-variance experiment uses 10-fold stratified
cross-validation and 30 bootstrap resamples per training fold on Madelon,
Jasmine, and Bioresponse. The sensitivity experiment varies the feature
subspace and row-sampling ratios on all five datasets. The resource experiment
uses identical folds, hardware, and thread counts for all compared methods.

## Installation

The code was developed with Python 3.12. Create an isolated environment and
install the required packages:

```bash
python -m venv .venv
```

Linux or macOS:

```bash
source .venv/bin/activate
pip install numpy pandas scikit-learn psutil threadpoolctl matplotlib
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
pip install numpy pandas scikit-learn psutil threadpoolctl matplotlib
```

## Quick Start

```python
from rainboost_paper_experiments import RAIN

model = RAIN(
    T=100,
    lr=0.01,
    max_depth=6,
    subspace_ratio=0.5,
    sample_ratio=0.8,
    newton_reg=1.0,
    clip_value=3.0,
    eps_y=1e-7,
    eps_x=1e-7,
    eps_s=1e-7,
    random_state=42,
)

model.fit(X_train, y_train)
probability = model.predict_proba(X_test)[:, 1]
prediction = model.predict(X_test)
```

`X_train` and `X_test` must be finite numeric arrays, and the labels must be
encoded as `0` and `1`. Missing-value imputation and feature scaling should be
fitted on the training partition only.

## Running the Reference Ablation Runner

The reference runner provides a paired AGGR/Newton ablation on the OpenML
Jasmine dataset and records convergence, timing, and process-memory results.
The dataset is downloaded automatically on first use. The complete paper
ablation on Madelon and Bioresponse is available through
`experiments/run_ablation.py`.

```bash
python rainboost_paper_experiments.py \
  --datasets jasmine \
  --seeds 42 \
  --folds 10 \
  --split-seed 42 \
  --T 100 \
  --lr 0.01 \
  --max-depth 6 \
  --subspace-ratio 0.5 \
  --sample-ratio 0.8 \
  --newton-reg 1.0 \
  --clip-value 3.0 \
  --eps-y 1e-7 \
  --eps-x 1e-7 \
  --eps-s 1e-7 \
  --time-repeats 3 \
  --output results
```

The script creates a timestamped directory under `results/`. Important files
include:

| File | Description |
| --- | --- |
| `metadata.json` | Arguments, package versions, hardware, and protocol |
| `splits/*.npz` | Exact train/test indices for every fold |
| `raw_results.csv` | Metrics, fit time, and process-memory measurements |
| `summary.csv` | Cross-validation summaries by method |
| `paired_summary.csv` | Paired component-effect summaries |
| `ablation_table.csv` | Compact ablation table |
| `learning_curves.csv` | Per-round training and held-out losses |
| `*_convergence.pdf` | Convergence curves by round and training time |

## Evaluation Protocol

- All variants use the same stratified folds, preprocessing, row-sampling
  schedule, tree class, iteration budget, and subspace size.
- Imputation and scaling are fitted independently inside each training fold.
- AGGR and uniform sampling draw the same number of features.
- CPU thread pools are restricted to one thread for timing comparisons.
- Fit time excludes downloading, preprocessing, prediction, and plotting.
- Peak memory is sampled as process resident-set size (RSS) in an isolated
  worker process and includes native-library allocations.
- No hyperparameter search or test-based early stopping is performed by the
  ablation runner.

## Notes on Reproducibility

The command above passes the camera-ready experimental parameters explicitly.
Run metadata and model configurations are saved with every experiment. For
additional stability analysis, supply multiple seeds, for example
`--seeds 42 43 44 45 46`. Seed variation is reported after averaging the same
cross-validation folds and should not be interpreted as a population
confidence interval.

Each experiment records its search spaces or fixed configuration, selected
hyperparameters, thread counts, data splits, and software versions in its
output directory.

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{su2027rainboost,
  title     = {Gradient-Guided Subspace Sampling for Regularized Newton-Style Boosting},
  author    = {Su, Ye and Garc{\'i}a-Gil, Diego and Guo, Jipeng and Zhao, Longlong},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Authors

- Ye Su
- Diego García-Gil
- Jipeng Guo
- Longlong Zhao (corresponding author)

Questions and reproducibility reports are welcome through GitHub Issues.
