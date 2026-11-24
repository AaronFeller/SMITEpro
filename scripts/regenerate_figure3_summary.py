#!/usr/bin/env python3
"""Rebuild the Figure 3 summary from external prediction and baseline-metric archives."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from baselines.ensembles import evaluate_ensemble2, evaluate_ensemble3
from baselines.metrics import evaluate

METRICS = ['Top 1% Precision', 'Enrichment Factor', 'Mean Top-N Fitness']
BUDGETS = [10, 20, 30, 40]
SHOTS = [16, 32, 64, 128]
MODEL_METHODS = [
    'EVOLVEpro', 'SMITEpro', 'Ensemble', 'Ensemble2',
    'Kermut ESMC Sequence GP', 'MLDE One-Hot RF', 'Random', 'MSA PSSM',
]
KEYS = ['assay', 'train_size', 'metric', 'N']


def minmax(series):
    return (series - series.min()) / (series.max() - series.min() + 1e-8)


def historical_metrics_from_predictions(directory):
    records = []
    for path in sorted(Path(directory).glob('*_final_predictions_shot*.csv')):
        assay, shots_text = path.name.removesuffix('.csv').rsplit('_final_predictions_shot', 1)
        shots = int(shots_text)
        if shots not in SHOTS:
            continue
        frame = pd.read_csv(path)
        if 'is_train' in frame:
            frame = frame.loc[~frame.is_train.astype(str).str.lower().isin(['true', '1'])].copy()
        scores = {
            'EVOLVEpro': frame.pred_epro,
            'SMITEpro': frame.pred_my_method,
            'Ensemble': (minmax(frame.pred_my_method) + minmax(frame.pred_epro)) / 2,
        }
        for method, score in scores.items():
            records.append(evaluate(frame.assign(pred_score=score), assay, shots, method, budgets=BUDGETS))
    if not records:
        raise ValueError(f'No historical predictions found in {directory}')
    return pd.concat(records, ignore_index=True)


def regenerate(args):
    historical = (pd.read_csv(args.historical_metrics) if args.historical_metrics
                  else historical_metrics_from_predictions(args.predictions_dir))
    external = pd.read_csv(args.external_metrics)
    ensemble2 = evaluate_ensemble2(args.ensemble_archive, args.predictions_dir,
                                   budgets=BUDGETS, min_sites=100)
    for flag in ['smoke_test', 'synthetic_resources']:
        if flag in external:
            external = external.loc[~external[flag].astype(str).str.lower().isin(['true', '1'])].copy()
    if 'budget_supported' in external:
        external = external.loc[external.budget_supported.astype(str).str.lower().isin(['true', '1'])].copy()
    for frame in [historical, external, ensemble2]:
        frame['method'] = frame.method.replace({'Combined': 'Ensemble'})
        frame['assay'] = frame.system.str.replace(r'_final_predictions_shot\d+$', '', regex=True)

    combined = pd.concat([historical, external, ensemble2], ignore_index=True)
    combined = combined.loc[combined.num_sites.ge(100) & combined.metric.isin(METRICS)
                            & combined.N.isin(BUDGETS) & np.isfinite(combined.value)].copy()
    models = combined.loc[combined.method.isin(MODEL_METHODS) & combined.train_size.isin(SHOTS)]
    means = models.groupby(KEYS + ['method'], as_index=False).value.mean()
    coverage = means.groupby(KEYS).method.nunique()
    shared = coverage.loc[coverage.eq(len(MODEL_METHODS))].reset_index()[KEYS]
    matched = means.merge(shared, on=KEYS, how='inner', validate='many_to_one')
    if matched.empty:
        raise ValueError('No matched assay/K/metric/budget panels contain every method.')

    zero_records = []
    for assay, shots in shared[['assay', 'train_size']].drop_duplicates().itertuples(index=False, name=None):
        path = Path(args.predictions_dir) / f'{assay}_final_predictions_shot{shots}.csv'
        predictions = pd.read_csv(path, usecols=lambda c: c in {'mutant', 'target', 'delta_esm', 'is_train'})
        if 'is_train' in predictions:
            predictions = predictions.loc[~predictions.is_train.astype(str).str.lower().isin(['true', '1'])].copy()
        if predictions.empty or predictions.mutant.duplicated().any():
            raise ValueError(f'Empty or duplicate held-out variants in {path.name}')
        predictions = predictions.rename(columns={'delta_esm': 'pred_score'})
        evaluated = evaluate(predictions, assay, shots, 'Zero-Shot ESM', budgets=BUDGETS)
        evaluated['assay'] = assay
        zero_records.append(evaluated)
    zero = pd.concat(zero_records, ignore_index=True)
    zero = zero.loc[zero.metric.isin(METRICS) & zero.budget_supported & np.isfinite(zero.value)]
    zero = shared.merge(zero, on=KEYS, how='left', validate='one_to_one')
    if zero.value.isna().any():
        raise ValueError('Zero-shot evaluation does not cover every matched panel.')
    matched = pd.concat([matched, zero], ignore_index=True)
    ensemble3 = evaluate_ensemble3(args.ensemble_archive, args.predictions_dir,
                                   budgets=BUDGETS, min_sites=100)
    ensemble3['assay'] = ensemble3.system.str.replace(r'_final_predictions_shot\d+$', '', regex=True)
    ensemble3 = ensemble3.loc[ensemble3.metric.isin(METRICS) & ensemble3.budget_supported]
    ensemble3 = shared.merge(ensemble3, on=KEYS, how='left', validate='one_to_one')
    if not np.isfinite(ensemble3.value.to_numpy()).all():
        raise ValueError('Ensemble3 does not cover every matched panel.')
    budget = pd.concat([matched, ensemble3], ignore_index=True)

    labels = {
        'Ensemble': 'SMITEpro + EVOLVEpro',
        'Kermut ESMC Sequence GP': 'Gaussian Process',
        'Zero-Shot ESM': 'Zero-shot ESMC',
        'MLDE One-Hot RF': 'MLDE One-Hot RF',
    }
    budget['display_method'] = budget.method.map(lambda m: labels.get(m, m))
    methods = [m for m in budget.method.unique() if 'mlde' not in m.lower()]
    result = budget.loc[budget.method.isin(methods) & budget.metric.isin(METRICS)
                        & budget.train_size.isin(SHOTS) & budget.N.isin(BUDGETS)].copy()
    expected = len(methods) * len(METRICS) * len(SHOTS) * len(BUDGETS)
    complete = result.groupby('assay').size()
    keep = complete.index[complete.eq(expected)]
    result = result.loc[result.assay.isin(keep)].copy()
    if len(keep) != 106:
        raise ValueError(f'Expected 106 complete assays, found {len(keep)}')
    return result.sort_values(['assay', 'train_size', 'metric', 'N', 'method']).reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions-dir', type=Path, required=True)
    parser.add_argument('--external-metrics', type=Path, required=True)
    parser.add_argument('--ensemble-archive', type=Path, required=True)
    parser.add_argument('--historical-metrics', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/proteinGym/figure3_summary.csv')
    args = parser.parse_args()
    result = regenerate(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(f'Wrote {len(result)} rows across 106 assays to {args.output}')


if __name__ == '__main__':
    main()

