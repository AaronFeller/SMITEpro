# Final HpaB data

These are the final data used for prospective-model documentation and manuscript figures. No Prism reconciliation or intermediate analysis files are included.

- `training.csv`: 387 background-specific training rows (330 retained measured rows and 57 derived residual rows).
- `run_config.json`: exact pooled-model seeds, backgrounds, training settings, and candidate-consensus settings.
- `candidates.csv`: final 120 selected candidates; 119 were experimentally assayed.
- `measurements.csv`: 349 final replicate measurements with variant, background, replicate, and relative activity.
- `variant_summary.csv`: 125 rows (119 candidates and six controls) with final N, mean, SD, and SE relative to background and WT.
- `prior_training.csv`: 375 prior variants with fold-WT activity used in the prior-mutant supplementary comparison.
- `stability_predictions.csv`: saved StabilityArc scores for all 119 candidates.
- `HpaBC_values_by_plate.xlsx`: clean plate-level biological measurements.

Generate Figures 4 and 5 and supplementary HpaB panels with:

```bash
python scripts/plot_figures_4_5.py
python scripts/plot_hpab_supplement.py
```
