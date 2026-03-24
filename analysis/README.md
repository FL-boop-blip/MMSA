# Analysis Directory Layout

```text
analysis/
  README.md
  mechanism/
    README.md
    build_mechanism_csv.py
    plot_mechanism.py
```

Per-run outputs are written under each run directory:

```text
results/fed_runs/<suite_or_method>/<run_name>/
  analysis/
    confidence_error_samples.csv
    reliability_vs_quality.csv
    rho_evolution.csv
    rho_distribution_by_round.csv
    admm_residuals.csv
    reliability_group_performance.csv
    reliability_group_clients.csv
    mechanism_stats.json
    plots/
      confidence_vs_error.png
      confidence_vs_loss.png
      reliability_vs_quality.png
      rho_evolution.png
      rho_distribution.png
      admm_residuals.png
      high_vs_low_reliability.png
```
