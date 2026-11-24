import argparse
import hashlib
import json
import re
from decimal import Decimal
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator
from scipy.stats import spearmanr


BACKGROUNDS = [
    'WT', 'A199P', 'I29V_A199P', 'I29V_A199P_D354K',
    'I29V_A199P_D354K_G122A', 'I29V_A199P_D354K_H454Q_H372P',
]
NEXT_BACKGROUNDS = {
    'WT': ['A199P'],
    'A199P': ['I29V_A199P'],
    'I29V_A199P': ['I29V_A199P_D354K'],
    'I29V_A199P_D354K': [
        'I29V_A199P_D354K_G122A', 'I29V_A199P_D354K_H454Q_H372P',
    ],
}


def canonical(value):
    if str(value).upper() == 'WT':
        return ()
    parsed = [re.fullmatch(r'([A-Z])(\d+)([A-Z])', token) for token in re.split('[:_]', str(value))]
    if not parsed or not all(parsed):
        raise ValueError(f'Invalid mutation label: {value}')
    result = tuple(sorted((match[1], int(match[2]), match[3]) for match in parsed))
    if len({position for _, position, _ in result}) != len(result):
        raise ValueError(f'Duplicate mutation positions: {value}')
    return result
    return summary, factors, [plate_path, *sources]


def log_limits(summary, reference='wt'):
    means = summary[f'mean_relative_{reference}'].to_numpy()
    deviations = summary[f'sem_relative_{reference}'].fillna(0).to_numpy()
    endpoints = np.concatenate([means, means - deviations, means + deviations, [1]])
    positive = endpoints[endpoints > 0]
    return float(positive.min() / 1.8), float(positive.max() * 1.6)


def add_next_steps(summary):
    controls = summary.loc[summary['is_control']].set_index('variant')
    additions = []
    for background, next_backgrounds in NEXT_BACKGROUNDS.items():
        parent = controls.loc[background]
        for variant in next_backgrounds:
            record = controls.loc[variant].to_dict()
            record.update(
                variant=variant, background=background, round=parent['round'],
                added_mutation=variant if background == 'WT' else variant.removeprefix(background + '_'),
                background_fold_wt=parent['background_fold_wt'], is_next_step=True,
            )
            for statistic in ('mean', 'sd', 'sem'):
                record[f'{statistic}_relative_background'] = record[f'{statistic}_relative_wt'] / parent['background_fold_wt']
            additions.append(record)
    return pd.concat([summary.assign(is_next_step=False), pd.DataFrame(additions)], ignore_index=True)


def plot_summary(axis, record, position, lower, reference='wt', scale='log', background_mean=1, simple_style=False):
    mean, deviation = record[f'mean_relative_{reference}'], record[f'sem_relative_{reference}']
    if record.get('is_next_step', False):
        color = '#2468b4'
    elif record['is_control']:
        color = '#252b30' if record['variant'] == 'WT' and not simple_style else '#bd5c18'
        axis.axhspan(position - 0.43, position + 0.43, color='#f1f2f2', zorder=0)
    else:
        color = ('#238b57' if simple_style else '#087e82') if mean > background_mean else '#78838c'
    if mean < lower and scale == 'log':
        axis.scatter(lower, position, marker='<', color=color, s=28, clip_on=False, zorder=3)
        if np.isfinite(deviation) and mean + deviation > lower:
            axis.errorbar(lower, position, xerr=np.array([[0], [mean + deviation - lower]]),
                          fmt='none', color=color, capsize=2, elinewidth=1.1, zorder=2)
        axis.text(0.02, position, f'Mean {mean:.3g} (below axis limit)',
                  transform=axis.get_yaxis_transform(), va='center', fontsize=8, color=color)
        return
    if np.isfinite(deviation):
        left = max(mean - deviation, lower) if scale == 'log' else mean - deviation
        axis.errorbar(mean, position, xerr=np.array([[mean - left], [deviation]]),
                      fmt='none', color=color, capsize=3 if simple_style else 2,
                      elinewidth=1.6 if simple_style else 1.1, zorder=2)
        if scale == 'log' and mean - deviation <= lower:
            axis.scatter(lower, position, marker='<', color=color, s=20, clip_on=False, zorder=3)
    marker = 'D' if not simple_style and record['reconstruction_status'] == 'closest_approximate' and not record.get('is_next_step', False) else 'o'
    axis.scatter(mean, position, s=48 if simple_style else 28, marker=marker,
                 color=color, edgecolors='white', linewidths=0.5, zorder=3)


def fold_change_ticks(lower, upper):
    exponents = np.arange(int(np.ceil(np.log2(lower))), int(np.floor(np.log2(upper))) + 1)
    exponents = exponents[(exponents >= -1) | (exponents % 4 == 0) | (exponents == exponents[0])]
    ticks = np.exp2(exponents)
    labels = [str(int(2 ** int(exponent))) if exponent >= 0 else f'1/{2 ** int(-exponent)}'
              for exponent in exponents]
    return ticks, labels


def format_axis(axis, ordered, lower, upper, fontsize, reference='wt', scale='log', reference_line=1):
    if scale == 'log':
        axis.set_xscale('log', base=2)
        ticks, labels = fold_change_ticks(lower, upper)
        axis.set_xticks(ticks, labels)
    else:
        axis.set_xscale('linear')
    axis.set_xlim(lower, upper)
    axis.minorticks_off()
    axis.set_ylim(len(ordered) - 0.4, -0.7)
    axis.set_yticks(range(len(ordered)), ordered['variant'], fontsize=fontsize)
    axis.axvline(reference_line, linestyle='--', linewidth=1, color='#252b30')
    target = 'WT' if reference == 'wt' else 'selected background mean'
    axis.set_xlabel(f'Fold-change over {target} ({scale} scale)', fontsize=11, labelpad=8)
    axis.grid(axis='x', which='major', color='#dce1e3', linewidth=0.6)
    axis.grid(axis='y', color='#edf0f1', linewidth=0.4)
    axis.tick_params(axis='y', length=0)
    axis.tick_params(axis='x', labelbottom=True, labelsize=10)
    for label, control in zip(axis.get_yticklabels(), ordered['is_control']):
        if control:
            label.set_fontweight('bold')
    for side in ('top', 'right', 'left'):
        axis.spines[side].set_visible(False)


def draw(summary, output_directory, combined=False, reference='wt', scale='log', log_cutoff=0.25):
    if scale not in ('log', 'linear'):
        raise ValueError(f'Unsupported fold-change scale: {scale}')
    if not np.isfinite(log_cutoff) or not 0 < log_cutoff < 1:
        raise ValueError('WT log cutoff must be finite and strictly between zero and one.')
    background_means = summary.loc[summary['is_control']].set_index('background')['mean_relative_background']
    if not combined:
        summary = add_next_steps(summary) if reference == 'wt' and scale == 'log' else summary.assign(is_next_step=False)
        if reference == 'background':
            summary['display_background_mean'] = summary['background'].map(background_means)
            if not np.isfinite(summary['display_background_mean']).all() or summary['display_background_mean'].le(0).any():
                raise ValueError('Selected background means must be finite and positive.')
            for statistic in ('mean', 'sd', 'sem'):
                summary[f'{statistic}_relative_background'] /= summary['display_background_mean']
    lower, upper = log_limits(summary, reference=reference)
    data_directory = Path(__file__).resolve().parents[1] / 'hpab'
    measurements = pd.read_csv(data_directory / 'measurements.csv')
    assert set(measurements['variant']) == set(summary.loc[~summary['is_control'], 'variant'])
    value_column = f'relative_{reference}'
    display_values = measurements[value_column].to_numpy()
    if not combined and reference == 'background':
        display_values = display_values / measurements['background'].map(background_means).to_numpy()
        for record in summary.loc[summary['is_next_step']].itertuples():
            values = measurements.loc[measurements['variant'].eq(record.variant), 'relative_wt'].to_numpy()
            display_values = np.concatenate([display_values, values / record.background_fold_wt / record.display_background_mean])
    positive_values = display_values[display_values > 0]
    lower = min(lower, float(positive_values.min()) / 1.8)
    upper = max(upper, float(positive_values.max()) * 1.6)
    if scale == 'log' and reference == 'wt':
        lower = log_cutoff
    if scale == 'linear':
        means = summary[f'mean_relative_{reference}']
        errors = summary[f'sem_relative_{reference}'].fillna(0)
        lower = min(float(display_values.min()), float((means - errors).min()), 0)
        upper = max(float(display_values.max()), float((means + errors).max()), 1)
        padding = 0.05 * (upper - lower)
        lower, upper = lower - padding, upper + padding
    random = np.random.default_rng(20261020)
    independent_axes = not combined and reference == 'wt' and scale == 'linear'
    if combined:
        figure, axis = plt.subplots(figsize=(15, 32), layout='constrained')
        axes = np.array([axis])
        groups = [summary]
        stem = f'hpab_experimental_all_variants_{reference}'
    else:
        figure_size = (14.5, 14) if independent_axes else (18, 16)
        figure, axes = plt.subplots(2, 3, figsize=figure_size, sharex=not independent_axes, layout='constrained')
        figure.get_layout_engine().set(hspace=0.07, wspace=0.05)
        if independent_axes:
            figure.get_layout_engine().set(rect=(0.02, 0.02, 0.96, 0.96))
            figure.supxlabel('Fold-change over WT', fontsize=14)
        groups = [summary.loc[summary['round'].eq(number)] for number in range(1, 7)]
        stem = f'hpab_experimental_rounds_{reference}'
    if scale == 'linear':
        stem += '_linear_scale'
    for panel_number, (axis, panel) in enumerate(zip(axes.flat, groups), start=1):
        mean_column = f'mean_relative_{reference}'
        sort_columns = ['round', mean_column, 'variant'] if combined else [mean_column, 'variant']
        sort_ascending = [True, False, True] if combined else [False, True]
        ordered = panel.sort_values(sort_columns, ascending=sort_ascending, kind='stable')
        reference_line = 1
        if independent_axes:
            panel_values = measurements.loc[measurements['variant'].isin(panel['variant']), value_column]
            means = panel[mean_column]
            errors = panel[f'sem_relative_{reference}'].fillna(0)
            lower = min(float(panel_values.min()), float((means - errors).min()), 0)
            upper = max(float(panel_values.max()), float((means + errors).max()), 1)
            padding = 0.05 * (upper - lower)
            lower, upper = lower - padding, upper + padding
            reference_line = panel.loc[panel['is_control'] & ~panel['is_next_step'], mean_column].item()
        format_axis(axis, ordered, lower, upper, 14 if independent_axes else 8 if combined else 10,
                    reference=reference, scale=scale, reference_line=reference_line)
        if independent_axes:
            axis.set_xlabel('')
            axis.tick_params(axis='x', labelsize=14)
            axis.xaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=4))
        for position, record in enumerate(ordered.to_dict('records')):
            values = measurements.loc[measurements['variant'].eq(record['variant']), value_column].to_numpy()
            if reference == 'background' and record.get('is_next_step', False):
                values = measurements.loc[measurements['variant'].eq(record['variant']), 'relative_wt'].to_numpy() / record['background_fold_wt']
            if reference == 'background' and not combined:
                values = values / record['display_background_mean']
            jitter = position + random.uniform(-0.18, 0.18, len(values))
            positive = values >= lower if scale == 'log' else np.ones(len(values), dtype=bool)
            axis.scatter(values[positive], jitter[positive], s=22 if independent_axes else 13, color='#b9bfc3', alpha=0.7,
                         edgecolors='none', zorder=1.5, label='_individual_measurements')
            if (~positive).any():
                axis.scatter(np.full((~positive).sum(), lower), jitter[~positive], marker='<',
                             s=16, color='#b9bfc3', alpha=0.8, edgecolors='none',
                             zorder=1.5, clip_on=False, label='_below_axis_measurements')
            plot_summary(axis, record, position, lower, reference=reference, scale=scale,
                         background_mean=reference_line if independent_axes else 1, simple_style=independent_axes)
        if combined:
            axis.tick_params(axis='x', top=True, labeltop=True)
            block_ends = ordered.groupby('round', sort=False).size().cumsum().iloc[:-1]
            for block_end in block_ends:
                axis.axhline(block_end - 0.5, color='#252b30', linewidth=1.2, zorder=4)
        else:
            background = BACKGROUNDS[panel_number - 1]
            title = background.replace('_', ' + ')
            if panel_number >= 5:
                title = 'I29V + A199P + D354K\n+ ' + ('G122A' if panel_number == 5 else 'H454Q + H372P')
            if independent_axes:
                panel_title = f'Round {panel_number}\n{title}'
            else:
                panel_title = f'{chr(64 + panel_number)}  Round {panel_number}: {title}'
            axis.set_title(panel_title,
                           loc='left', fontsize=14 if independent_axes else 12, fontweight='bold', pad=12)
            axis.set_yticklabels([
                'Next: ' + record.added_mutation.replace('_', ' + ') if record.is_next_step
                else 'Background' if record.is_control else record.added_mutation
                for record in ordered.itertuples()
            ])
            for label, record in zip(axis.get_yticklabels(), ordered.itertuples()):
                if record.is_next_step:
                    label.set_color('#2468b4')
    target = 'WT' if reference == 'wt' else 'background'
    handles = [
        Line2D([], [], marker='o', linestyle='none', color=color, label=label)
        for color, label in [('#087e82', f'Mean above {target}'), ('#78838c', f'Mean at or below {target}'),
                     ('#bd5c18', 'Evolved background'), ('#252b30', 'WT control')]
    ]
    handles.append(Line2D([], [], marker='o', linestyle='none', color='#b9bfc3',
                          markersize=4, label='Plate measurements; bars = SE'))
    if not combined and summary['is_next_step'].any():
        handles.append(Line2D([], [], marker='o', linestyle='none', color='#2468b4',
                              markersize=5, label='Next-step background'))
    if scale == 'log':
        boundary_label = f'Left markers: values or SE below {lower:g}x WT' if reference == 'wt' else 'Left markers: below axis limit'
        handles.append(Line2D([], [], marker='<', linestyle='none', color='#78838c',
                              markersize=5, label=boundary_label))
    if not independent_axes:
        figure.legend(handles=handles, loc='outside upper center' if combined else 'outside lower center',
                      ncol=2 if combined else 3, frameon=False, fontsize=10)
    figure.canvas.draw()
    assert all(axis.get_xscale() == scale for axis in axes.flat)
    assert sum(len(axis.get_yticklabels()) for axis in axes.flat) == len(summary)
    for extension in ('png', 'pdf'):
        figure.savefig(output_directory / f'{stem}.{extension}', dpi=300,
                       bbox_inches=None if independent_axes else 'tight')
        if independent_axes:
            figure.savefig(output_directory / f'fig4_hpab_experiment.{extension}', dpi=300)
    plt.close(figure)


def draw_stability(summary, data_directory, output_directory):
    prediction_path = data_directory / 'stability_predictions.csv'
    predictions = pd.read_csv(prediction_path)
    candidates = summary.loc[~summary['is_control']].copy()
    candidates['_key'] = [
        (canonical(background), canonical(added))
        for background, added in zip(candidates['background'], candidates['added_mutation'])
    ]
    predictions['_key'] = [
        (canonical(background), canonical(added))
        for background, added in zip(predictions['normalization_background'], predictions['added_mutation'])
    ]
    assert len(candidates) == len(predictions) == 119
    assert set(candidates['_key']) == set(predictions['_key'])
    scores = ['stabilityarc_stability_score', 'stabilityarc_predicted_ddG']
    candidates = candidates.merge(predictions[['_key', *scores]], on='_key', validate='one_to_one').drop(columns='_key')
    assert np.isfinite(candidates[[*scores, 'mean_relative_background']].to_numpy()).all()
    np.testing.assert_allclose(candidates[scores[1]], -candidates[scores[0]])
    candidates['predicted_destabilizing'] = candidates[scores[0]] < 0
    candidates['above_background'] = candidates['mean_relative_background'] > 1
    candidates['nonpositive_mean'] = candidates['mean_relative_background'] <= 0
    lower = min(-0.15, float(candidates['mean_relative_background'].min()) - 0.05)
    upper = max(2.8, float(candidates['mean_relative_background'].max()) + 0.15)
    x_limits = (-5.0, 2.0)
    assert candidates[scores[0]].between(*x_limits).all()
    colors = {False: '#67737d', True: '#138576'}
    statistics = []
    with plt.rc_context({'font.size': 11, 'axes.titlesize': 12, 'axes.labelsize': 12}):
        figure, axes = plt.subplots(2, 3, figsize=(14.5, 10), sharex=True, sharey=True, layout='constrained')
        figure.get_layout_engine().set(rect=(0, 0.1, 1, 0.9))
        plotted_count = 0
        for panel_index, (axis, background) in enumerate(zip(axes.flat, BACKGROUNDS)):
            cohort = candidates.loc[candidates['background'].eq(background)]
            axis.set_yscale('linear')
            axis.set_ylim(lower, upper)
            axis.set_xlim(x_limits)
            axis.set_yticks(np.arange(0, upper, 0.5))
            axis.add_patch(Rectangle((x_limits[0], lower), -x_limits[0], 1 - lower,
                                     facecolor='#f6e9e6', edgecolor='none', zorder=0))
            axis.axhline(1, color='#727b80', linewidth=1, linestyle='--', zorder=1)
            axis.axvline(0, color='#969696', linewidth=1, linestyle='--', zorder=1)
            axis.spines[['top', 'right']].set_visible(False)
            axis.spines[['bottom', 'left']].set_color('#b7b7b7')
            axis.tick_params(color='#b7b7b7', labelsize=10)
            for above_background in (False, True):
                points = cohort.loc[cohort['above_background'].eq(above_background)]
                axis.errorbar(points[scores[0]], points['mean_relative_background'],
                              yerr=points['sem_relative_background'], fmt='none',
                              ecolor=colors[above_background], alpha=0.6, capsize=2, linewidth=0.8, zorder=2)
                axis.scatter(points[scores[0]], points['mean_relative_background'],
                             color=colors[above_background], s=60 if above_background else 46,
                             edgecolors='white', linewidths=0.65, zorder=3)
                plotted_count += len(points)
            nonpositive = cohort.loc[cohort['nonpositive_mean']]
            axis.set_xticks([-4, -2, 0, 2])
            if panel_index == 4:
                axis.set_xlabel('StabilityArc score\n(negative = predicted destabilization)', fontsize=11, labelpad=8)
            substitutions = background.split('_')
            title = '\n'.join(':'.join(substitutions[start:start + 3]) for start in range(0, len(substitutions), 3))
            correlation = float(spearmanr(cohort[scores[0]], cohort['mean_relative_background']).statistic)
            n_destab = int(cohort['predicted_destabilizing'].sum())
            n_destab_below = int((cohort['mean_relative_background'].lt(1) & cohort['predicted_destabilizing']).sum())
            axis.set_title(title, loc='left', pad=22, fontweight='bold')
            axis.text(0, 1.02, f'Correctly filtered: {n_destab_below}/{n_destab}',
                      transform=axis.transAxes, fontsize=10.5, color='#444444', va='bottom')
            statistics.append({
                'background': background, 'candidates': len(cohort), 'spearman_rho': correlation,
                'above_background': int(cohort['above_background'].sum()),
                'below_background': int(cohort['mean_relative_background'].lt(1).sum()),
                'nonpositive_means': len(nonpositive),
                'destabilizing_above_background': int((cohort['above_background'] & cohort['predicted_destabilizing']).sum()),
                'destabilizing_below_background': n_destab_below,
            })
        assert plotted_count == len(candidates)
        figure.supylabel('Fold-change over matched background (mean +/- SE)', fontsize=12)
        figure.legend(handles=[
            Line2D([], [], marker='o', linestyle='none', color=colors[False], label='Below matched background'),
            Line2D([], [], marker='o', linestyle='none', color=colors[True], label='Above matched background'),
            Line2D([], [], linestyle='--', color='#727b80', label='Matched background = 1'),
            Patch(facecolor='#f6e9e6', label='Below background + predicted destabilizing'),
        ], loc='lower center', bbox_to_anchor=(0.5, 0.005), ncol=2, frameon=False, fontsize=9)
        figure.canvas.draw()
        for extension in ('png', 'pdf'):
            figure.savefig(output_directory / f'hpab_stability_posthoc.{extension}', dpi=300, bbox_inches='tight')
            figure.savefig(output_directory / f'fig5_hpab_stability.{extension}', dpi=300, bbox_inches='tight')
    return figure


def main():
    parser = argparse.ArgumentParser(description='Generate HpaB Figures 4 and 5 from final summary tables.')
    parser.add_argument('--output-dir', type=Path, default=Path(__file__).resolve().parents[1] / 'manuscript/figures')
    parser.add_argument('--wt-log-cutoff', type=float, default=0.25)
    args = parser.parse_args()
    data_directory = Path(__file__).resolve().parents[1] / 'hpab'
    summary = pd.read_csv(data_directory / 'variant_summary.csv')
    summary['reconstruction_status'] = 'final'
    args.output_dir.mkdir(parents=True, exist_ok=True)
    draw(summary, args.output_dir, log_cutoff=args.wt_log_cutoff)
    draw(summary, args.output_dir, reference='background')
    draw(summary, args.output_dir, scale='linear')
    draw(summary, args.output_dir, reference='background', scale='linear')
    draw(summary, args.output_dir, combined=True, log_cutoff=args.wt_log_cutoff)
    plt.close(draw_stability(summary, data_directory, args.output_dir))


if __name__ == '__main__':
    main()
