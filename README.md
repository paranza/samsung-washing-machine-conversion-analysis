# Samsung Washing-Machine Conversion Analysis

This project studies where a future online conversion test should focus: core-priced or higher-priced Samsung washing machines.

## Summary

The analysis uses an anonymized, multi-brand retail event dataset. In the primary controlled logistic-regression model, estimated purchase conversion was 3.03% for core-priced products and 2.30% for higher-priced products. Higher-priced products had lower modeled conversion across the data-sufficient sensitivity checks, though the size of the difference depended on the price threshold.

The analysis recommends prioritizing the core-priced tier for a first test because it has more traffic. These are observational comparisons. They do not predict the causal impact of a test or its expected uplift.

## Data access and attribution

Raw data and data-derived outputs are not included in this repository. The analysis uses the course-provided `electronics_market_behavior.csv`, an anonymized educational subset derived from the [REES46 Marketing Platform](https://rees46.com/). Obtain the file through authorized course access and follow its attribution and use restrictions. Do not redistribute it.

For local analysis, place the authorized file at:

```text
datasets/01_LG_Electronics_Appliances/electronics_market_behavior.csv
```

The dataset covers 1 October through 30 November 2019. The source store, country and currency are unknown. It is not proprietary Samsung data and should not be described as current Italian customer behavior.

## Methods

- Clean event records and construct one observation per first view of a product in a browsing session. A purchase counts only when it follows that view in the same session.
- Assign product price tiers using each product's median first-view price, without using purchase outcomes to choose the tier boundaries: Core below 450, Higher from 450 to below 700, and Premium at 700 or above.
- Estimate purchase conversion with logistic regression, controlling for timing and prior shopping activity. Validate on later weeks.
- Check sensitivity to alternative price thresholds, price definitions and model controls.

The 450 boundary is defensible but not uniquely determined by the price distribution, so it should be read as a working cutoff rather than a natural break. The price units are those in the source dataset and are not identified.

## Setup and reproduction

Use Python 3.13 and install the required packages:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

After placing the authorized dataset at the path above, run these scripts from the repository root in order:

```powershell
python code/build_cleaning.py
python code/build_tiers.py
python code/build_models.py
python code/build_robustness.py
```

The scripts regenerate the four notebooks in `code/` without saving cell outputs. Intermediate tables and figures are written locally under `work/` and `figures/`. They and the input data are not included here. The pipeline does not create HTML files.

## AI use

Generative AI assisted code development, chart and notebook formatting, and drafting this README. The team developed the research question and analytical decisions.
