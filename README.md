# Freight Mode Analysis: What 6 Million Shipments Say About Value and Mode

**Finding.** Across 5,978,523 U.S. freight shipments, an air shipment carries roughly 181% more dollar value than an otherwise identical truck shipment, weight drives value far more than distance (a 1% weight increase raises value 0.55%, versus 0.20% for distance), and rail is the only mode that hauls less value than truck (about 6% less). The model explains 61% of the variation in shipment value.

**Live tool.** [carlosm588.github.io/freight-mode-recommender](https://carlosm588.github.io/freight-mode-recommender/) turns the same data into a recommender. Enter a shipment's distance, weight, and product type, and it shows how the U.S. market actually moves freight like yours.

## The question

Given a shipment's characteristics, what value does it carry, and how does the transport mode change that value once weight, distance, and commodity are held equal? Value drives insurance, mode selection, and load priority, so a defensible answer beats a rule of thumb.

## The data

2017 Commodity Flow Survey (CFS) Public Use File, the joint U.S. Census Bureau and Bureau of Transportation Statistics survey of domestic freight. One 500 MB CSV. After dropping records with non-positive value, weight, or distance, 5,978,523 shipments remained. Each record carries value, weight, great-circle distance, mode, SCTG commodity code, and flags for hazmat, export, and temperature control.

## The method

Multiple OLS regression on log(shipment value) with log weight, log distance, mode group (truck as baseline), top-10 commodity dummies, and the three flags. 20 predictors. Built in Python with pandas and statsmodels, validated with VIF for multicollinearity and residual and Q-Q diagnostics. Log coefficients are exponentiated to read as percentage differences in dollar value.

## Headline numbers

| Result | Value |
|---|---|
| Shipments analyzed | 5,978,523 |
| R-squared | 0.61 (Cohen's f-squared 1.54, a large effect) |
| Weight elasticity | +0.55% value per +1% weight |
| Distance elasticity | +0.20% value per +1% distance |
| Air vs truck | +181% value |
| Rail vs truck | -6% value |
| Export flag | +127% value |
| Temperature-controlled flag | +56% value |
| Hazmat flag | -30% value |

All predictors p < 0.001. Every figure above comes straight from `analysis/output/`.

## What it changes

A logistics team can flag mispriced or mis-routed loads, set insurance and handling tiers by expected value, and benchmark a carrier's freight mix against what the value profile predicts, instead of leaning on "air is for expensive stuff."

## Repo contents

| Path | What it is |
|---|---|
| `index.html` | The interactive recommender. Self-contained, survey data embedded, runs offline in any browser. |
| `analysis/cfs_regression_analysis.py` | The full regression pipeline (load, clean, model, validate, plot). |
| `analysis/output/` | Every number cited above. Coefficients, OLS summary, VIF, descriptive stats, and figures. |

## Run it

The tool. Open `index.html` in a browser, or use the live link above.

The analysis. Download the CFS 2017 PUF CSV from the Census Bureau, place it at `data/cfs_2017_puf.csv` (or set `CFS_DATA`), then run `python3 analysis/cfs_regression_analysis.py`. Requires pandas, statsmodels, numpy, matplotlib. Outputs land in `output/`.

Built by Carlos Martinez Jr. as a graduate business-analytics project at Park University. More at [carlosmartinezai.com](https://carlosmartinezai.com).
