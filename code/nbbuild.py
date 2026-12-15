"""Helper used by the four build scripts to make notebooks 02 to 05.

Each build script lists the cells of one notebook:

    md("...")     a text cell
    code("...")   a code cell

build(...) runs the code cells in order and writes the notebook in code/:

    <name>.ipynb   the notebook without saved outputs

Paths start from the Group Project folder (the parent of code/), so the
scripts can be run from any folder.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path

# Group Project folder (this file is in <Group Project>/code/).
ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code"
CODE.mkdir(exist_ok=True)
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

# Save charts to files without opening a window.
os.environ["MPLBACKEND"] = "Agg"
os.environ["MPLCONFIGDIR"] = str(ROOT / "work" / "matplotlib_cache")

# Cells of the notebook being built: (kind, text, optional local figure name).
CELLS = []


# First cell of every notebook: folders, seed, chart style.
PREAMBLE = """
from pathlib import Path
import os
import json

os.environ.setdefault('MPLBACKEND', 'Agg')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Folders. All paths are relative.
# Find the Group Project folder when the notebook runs from the root or code/.
HERE = Path.cwd().resolve()
CANDIDATES = [HERE, *HERE.parents]
ROOT = next((path for path in CANDIDATES
             if (path / 'datasets').is_dir()
             or ((path / 'README.md').is_file() and (path / 'requirements.txt').is_file())), HERE)
FIG = ROOT / 'figures'            # charts
FIG.mkdir(exist_ok=True)
CLEAN = ROOT / 'work' / 'clean'   # local tables passed between notebooks
CLEAN.mkdir(parents=True, exist_ok=True)
SOURCE = ROOT / 'datasets/01_LG_Electronics_Appliances/electronics_market_behavior.csv'

# Fixed seed, so random steps give the same result every run.
SEED = 30420

# Display and chart style.
pd.set_option('display.width', 200)
pd.set_option('display.max_columns', 40)
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.titlesize': 14,
    'axes.spines.top': False, 'axes.spines.right': False,
    'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white',
    'axes.edgecolor': '#9BA7B4', 'text.color': '#17283C', 'axes.labelcolor': '#17283C',
    'xtick.color': '#42566B', 'ytick.color': '#42566B', 'grid.color': '#DDE5EC',
})
BLUE, TEAL, LIGHT, GOLD, RED = '#244F79', '#087F8C', '#B8CFDF', '#D69131', '#B5483B'


def savefig(fig, name):
    '''Save a chart in figures/ as PNG and PDF.'''
    fig.savefig(FIG / f'{name}.png', dpi=170, bbox_inches='tight')
    fig.savefig(FIG / f'{name}.pdf', bbox_inches='tight')
    plt.close(fig)
"""


# Setup cell shared by notebooks 04 and 05, so both use the same controls.
MODEL_SETUP = """
import warnings
import statsmodels.formula.api as smf
import patsy

# Hide notices about future library versions only.
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=DeprecationWarning)


def add_model_columns(first_views):
    '''Add the outcome and the control variables used by the logit models.

    All controls are known before the shopper first views the product.
    '''
    df = first_views.copy()

    # Outcome: 1 if the product was bought later in the same session.
    df['y'] = df.bought.astype(int)

    # Time of the view.
    df['week_label'] = df.week.dt.strftime('%m-%d')
    df['weekend'] = (df.weekday >= 5).astype(int)
    df['hourblock'] = pd.cut(df.hour, [-1, 5, 11, 17, 23],
                             labels=['00-05', '06-11', '12-17', '18-23']).astype(str)

    # Earlier in this session. log1p(x) = log(1 + x).
    df['log_prior_products'] = np.log1p(df.sess_prior_products)
    df['prior_brands'] = df.sess_prior_brands.clip(upper=3)    # 3 = 3 or more

    # Earlier sessions of the same user.
    df['log_prior_sessions'] = np.log1p(df.user_prior_sessions)
    df['prior_buyer'] = (df.user_prior_purchases > 0).astype(int)

    # True/False to 1/0.
    for column in ['sess_first_in_category', 'sess_prior_cart', 'user_viewed_product_before']:
        df[column] = df[column].astype(int)
    return df


# Control variables, as formula text.
HISTORY_CONTROLS = ('log_prior_products + prior_brands + sess_first_in_category + sess_prior_cart'
                    ' + log_prior_sessions + prior_buyer + user_viewed_product_before')
TIME_OF_DAY_CONTROLS = 'weekend + C(hourblock)'
CONTROLS = f'C(week_label) + {TIME_OF_DAY_CONTROLS} + {HISTORY_CONTROLS}'


def fit_logit(formula, data, cluster='user_id', groups=None):
    '''Fit a logit with clustered standard errors.

    Rows of the same user (or product) are not independent, so we cluster.
    Give `cluster` (a column name) or `groups` (group codes).
    '''
    if groups is None:
        groups = pd.factorize(data[cluster])[0]
    return smf.logit(formula, data).fit(disp=0, maxiter=200, cov_type='cluster',
                                        cov_kwds={'groups': groups})


def average_prediction(result, data, **set_to):
    '''Average predicted purchase probability if all rows had the given values.

    Example: average_prediction(m1, samsung, tier='Higher') is the purchase rate
    if all views were of higher-tier products, same shoppers and weeks.
    Also returns the gradient, needed for the standard error.
    '''
    scenario = data.assign(**set_to)
    X = np.asarray(patsy.dmatrix(result.model.data.design_info, scenario))
    p = 1 / (1 + np.exp(-X @ result.params.values))
    gradient = (X * (p * (1 - p))[:, None]).mean(axis=0)
    return p.mean(), gradient


def delta_se(result, gradient):
    '''Standard error of a prediction (delta method).'''
    return float(np.sqrt(gradient @ result.cov_params().values @ gradient))


def compare_scenarios(result, data, high, low):
    '''Compare two scenarios, for example higher tier against core.

    Returns both probabilities, their difference and their ratio, with 95%
    intervals. The ratio interval is computed on the log scale.
    '''
    p_high, grad_high = average_prediction(result, data, **high)
    p_low, grad_low = average_prediction(result, data, **low)

    diff = p_high - p_low
    diff_se = delta_se(result, grad_high - grad_low)

    log_ratio = np.log(p_high / p_low)
    log_ratio_se = delta_se(result, grad_high / p_high - grad_low / p_low)

    return {'p_low': p_low, 'p_high': p_high,
            'diff': diff, 'diff_lo': diff - 1.96 * diff_se, 'diff_hi': diff + 1.96 * diff_se,
            'ratio': np.exp(log_ratio),
            'ratio_lo': np.exp(log_ratio - 1.96 * log_ratio_se),
            'ratio_hi': np.exp(log_ratio + 1.96 * log_ratio_se)}
"""


def md(text):
    """Add a text cell."""
    CELLS.append(("markdown", text.strip(), None))


def code(source, figure=None):
    """Add a code cell, optionally noting a chart saved locally in figures/."""
    CELLS.append(("code", source.strip(), figure))


# ---------------------------------------------------------------------------
# Run the cells and write the files
# ---------------------------------------------------------------------------
def build(stem, title):
    """Run all cells in order and write <stem>.ipynb without saved outputs."""
    cells = [("code", PREAMBLE.strip(), None)] + CELLS
    notebook = {
        "cells": [],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python", "version": "3.13"}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    scope = {"__name__": "__main__"}   # variables shared by all cells
    start_folder = os.getcwd()
    os.chdir(ROOT)
    n_code = 0
    try:
        for kind, source, _figure in cells:
            if kind == "markdown":
                notebook["cells"].append({"cell_type": "markdown", "metadata": {}, "source": source})
                continue

            # Run cells to create local tables and charts, but do not save outputs.
            n_code += 1
            with contextlib.redirect_stdout(io.StringIO()):
                exec(compile(source, f"<{stem} cell {n_code}>", "exec"), scope)
            notebook["cells"].append({"cell_type": "code", "metadata": {}, "execution_count": None,
                                      "source": source, "outputs": []})
    finally:
        os.chdir(start_folder)

    notebook["metadata"]["title"] = title
    (CODE / f"{stem}.ipynb").write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{stem}: ran {n_code} code cells; wrote code/{stem}.ipynb without saved outputs.")
