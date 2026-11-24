# SMITEpro

Code, final result tables, experimental summaries, and manuscript files accompanying **Steering protein language models at single-residue resolution accelerates low-$N$ protein engineering**.

SMITEpro adapts ESMC-300M to a functional assay using site-masked LoRA tuning and a squared-target dynamic-margin ranking loss. The released ensemble averages independently min–max-normalized SMITEpro and EVOLVEpro predictions.

## Included

- Core SMITEpro/EVOLVEpro training and inference code.
- Matched-split baseline implementations and a compressed split-manifest archive.
- Final ProteinGym summary tables for Figures 2 and 3.
- Final developmental-ablation counts and the 34-assay ID mapping.
- Final HpaB training, candidate, measurement, summary, and stability tables.
- Manuscript source and the seven manuscript-referenced figures.
- Small plotting and summary-regeneration scripts.

Bulk per-variant ProteinGym predictions, model checkpoints, notebooks, historical metric dumps, Prism reconciliation files, and exploratory analyses are intentionally excluded.

## Setup

Python 3.12 and a CUDA-compatible PyTorch environment are recommended for model training and inference.

```bash
uv sync
# or: pip install -e .
```

## Run on a new protein

```bash
bash smitepro/run_ensemble.sh \
  examples/tiny_variants.csv TinyExample output/tiny_example
```

Input CSV columns:

- `wt_sequence`: parental amino-acid sequence (at most 2046 residues).
- `mutant`: substitution label such as `A199P` or `I29V:A199P`.
- `target`: functional score. Alternatively provide `DMS_score` and `DMS_score_bin` for midpoint scaling.

Outputs include SMITEpro, EVOLVEpro, zero-shot, and equal-weight ensemble scores.

## Regenerate manuscript figures

The included final summary tables are sufficient; no GPU or bulk predictions are required.

```bash
bash reproduce_figures.sh
```

This regenerates Figures 2–5 and supplementary HpaB panels into `manuscript/figures/`.

## Regenerate the Figure 3 summary from external archives

The bundled `results/proteinGym/figure3_summary.csv` is the final summary, not a collection of per-variant predictions. To rebuild it after a full benchmark rerun:

```bash
python scripts/regenerate_figure3_summary.py \
  --predictions-dir /path/to/historical_predictions \
  --external-metrics /path/to/baseline_evaluation_metrics.csv \
  --ensemble-archive /path/to/smitepro_mlde_seed101_per_mutant.zip
```

`--historical-metrics` is optional. If omitted, SMITEpro, EVOLVEpro, and their ensemble metrics are recomputed directly from the prediction files. The external baseline metrics are produced by the baseline harness. Figure 2's site-partition table can similarly be recomputed with:

```bash
python scripts/plot_figure2.py --recompute \
  --peft-dir /path/to/historical_predictions \
  --orig-dir /path/to/cv_folds_singles_substitutions
```

For full baseline runs, extract `baselines/splits.tar.gz` under `baselines/` and see `baselines/README.md` for external assay, MSA, and embedding requirements.

## Final data

- `results/proteinGym/`: Figure 2 site-partition metrics and the 106-assay Figure 3 summary.
- `developmental/`: final ablation counts and exact 21-assay overlap mapping.
- `hpab/`: final prospective training, candidates, replicate measurements, variant summaries, prior activities, and stability predictions. See `hpab/README.md`.
- `manuscript/`: manuscript source, bibliography, LaTeX class files, and referenced figures.

## License and citation

Released under the MIT License; see `LICENSE.txt` and `CITATION.cff`.
