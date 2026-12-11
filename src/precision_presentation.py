"""Presentation refinements kept separate from the frozen measurement implementation."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from analysis import save_chart
from boosting_benchmark import BENCHMARK_COLORS
from precision_core import LABELS
from precision_experiment import precision_charts as original_charts


def precision_charts(report, root):
    root = Path(root)
    # Preserve timing/prevalence figures, replacing the crowded operating-point panel.
    before=set(plt.get_fignums())
    original_charts(report, root)
    created=[number for number in plt.get_fignums() if number not in before]
    if created:plt.close(created[0])
    table = pd.DataFrame(report['operating_points'])
    primary = table[table.variant.eq('optimized') & table.allowed_loss_pp.eq(5)]
    y = np.load(root/'data/derived/precision_assessment.npz')['y_val']
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for row in primary.to_dict('records'):
        key = next(k for k,v in LABELS.items() if v == row['model'])
        p = np.load(root/'artifacts/models/precision_experiment/optimized'/key/'validation_scores.npy')
        precision, recall, _ = precision_recall_curve(y, p)
        color = BENCHMARK_COLORS[row['model']]
        axes[0].step(recall, precision, where='post', color=color, label=row['model'])
        axes[0].scatter(row['recall'], row['precision'], color=color,
                        marker='o' if row['recall_guard_passed'] else 'X', s=85, edgecolor='black', zorder=4)
    rf = table[table.model.eq('Random forest')].iloc[0]
    axes[0].scatter(rf.recall, rf.precision, marker='*', s=190, color=BENCHMARK_COLORS['Random forest'],
                    edgecolor='black', label='Fixed random forest', zorder=5)
    axes[0].set(xlabel='Phishing recall', ylabel='Phishing precision', xlim=(.75, 1), ylim=(.85, 1.005),
                title='Safer five-point policies; X marks failed guard')
    axes[0].legend(frameon=False, fontsize=9)
    for variant, marker in [('threshold_only', 's'), ('optimized', '^')]:
        subset = table[table.variant.eq(variant) & table.allowed_loss_pp.eq(5)]
        for row in subset.to_dict('records'):
            axes[1].scatter(-row['recall_delta_pp'], row['precision_delta_pp'], marker=marker, s=90,
                            facecolor=BENCHMARK_COLORS[row['model']], edgecolor='black', zorder=4)
    axes[1].axvline(5, color='#ba4c5a', linestyle='--', linewidth=1.5)
    axes[1].axvspan(5, 6, color='#ba4c5a', alpha=.1)
    axes[1].text(5.1, .1, 'Outside\nrecall budget', color='#963744', fontsize=9)
    axes[1].set(xlabel='Recall loss versus original model (percentage points)',
                ylabel='Precision gain (percentage points)', xlim=(0, 6), ylim=(0, 2.1),
                title='Quality gain and recall cost on validation')
    legend = [Line2D([], [], marker=m, color='none', markerfacecolor='#aab2b8', markeredgecolor='black',
                     label=label, markersize=8) for m,label in [('s','Threshold only'),('^','Model search')]]
    axes[1].legend(handles=legend, frameon=False, loc='upper left')
    save_chart(fig, root/'artifacts/charts', '14_precision_operating_points',
               'Training-chosen thresholds; inspected development assessment; CatBoost model-search policy fails recall guard')
