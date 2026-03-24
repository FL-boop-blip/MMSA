# Mechanism Analysis

This folder contains offline tools for mechanism analysis of uncertainty/reliability/ADMM.

## Offline Workflow

1. Run experiment with mechanism logging enabled:

```bash
bash scripts/run_mechanism_analysis.sh
```

2. Build CSV artifacts from one run directory:

```bash
python analysis/mechanism/build_mechanism_csv.py \
  --run-dir <results/fed_runs/.../<run_name>>
```

3. Plot figures from generated CSV files:

```bash
python analysis/mechanism/plot_mechanism.py \
  --analysis-dir <results/fed_runs/.../<run_name>/analysis>
```

## Expected Analysis Files

- `confidence_error_samples.csv`
- `reliability_vs_quality.csv`
- `rho_evolution.csv`
- `rho_distribution_by_round.csv`
- `admm_residuals.csv`
- `reliability_group_performance.csv`
- `reliability_group_clients.csv`
- `mechanism_stats.json`
- `plots/*.png`

## Metrics Mapping

- Confidence vs error/loss: from `confidence_error_samples.csv`
- Reliability vs client quality: from `reliability_vs_quality.csv`
- Rho distribution/evolution: from `rho_evolution.csv` + `rho_distribution_by_round.csv`
- ADMM primal/dual residual curves: from `admm_residuals.csv`
- High vs low reliability comparison: from `reliability_group_performance.csv`
