# Data

## Dataset

This project uses the **Diamonds** dataset (~54,000 records).

**Source:** [Kaggle — Diamonds by Shivam Agrawal](https://www.kaggle.com/datasets/shivam2503/diamonds)

The dataset is a price list snapshot from Tiffany & Co.'s American website (2017).

## Download Instructions

1. Download `diamonds.csv` from the Kaggle link above.
2. Place it in this `data/` folder.

## Schema

| Column    | Type        | Description                                      |
|-----------|-------------|--------------------------------------------------|
| `price`   | int         | Price in USD (target variable)                   |
| `carat`   | float       | Diamond weight                                   |
| `cut`     | categorical | Cut quality: Fair, Good, Very Good, Premium, Ideal |
| `color`   | categorical | Color grade: J (worst) to D (best)               |
| `clarity` | categorical | Clarity grade: I1 (worst) to IF (best)           |
| `depth`   | float       | Total depth percentage                           |
| `table`   | float       | Width of top of diamond relative to widest point |
| `x`       | float       | Length in mm                                     |
| `y`       | float       | Width in mm                                      |
| `z`       | float       | Depth in mm                                      |

## Preprocessing Applied

The loading function in `src/utils.py` applies the following cleaning steps at runtime:

- Removes rows with zero dimensions (`x`, `y`, or `z` = 0) — physically impossible values.
- Removes extreme outliers where any dimension exceeds 15 mm or carat exceeds 4.
