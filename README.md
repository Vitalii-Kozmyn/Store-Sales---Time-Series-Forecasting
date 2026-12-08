# Store Sales Forecasting

Daily sales forecasting for every store and product family of the Ecuadorian grocery chain Corporación Favorita. The project covers the full workflow: exploratory analysis and data cleaning, feature engineering, a LightGBM model with time-based validation, and an interactive Streamlit dashboard.

The model predicts `log(1 + sales)` for each store and product family pair with a 16-day forecasting horizon. On the held-out test period it reaches an RMSLE of 0.437, about 36% lower than the strongest naive baseline.

## Results

The data was split chronologically (70% / 15% / 15%, no shuffling): training covers 2013-02-21 to 2016-06-24 (1,589,625 rows). Early stopping used the validation set, and the test set was used only for the final evaluation.

| Set | Period | Rows | RMSLE | MAE | R² |
| --- | --- | --- | --- | --- | --- |
| Validation | 2016-06-24 to 2017-01-22 | 340,634 | 0.427 | 65.2 | 0.948 |
| Test | 2017-01-22 to 2017-08-15 | 340,635 | 0.437 | 67.9 | 0.960 |

Naive baselines on the test set, built from the `sales_lag_28` and `sales_lag_16` features, give an RMSLE of 0.687 and 0.720.

The gap between validation and test error is small, so early stopping did not noticeably overfit the validation period. Median absolute error (7.0) is about ten times lower than MAE (67.9): most predictions are close, and the largest misses are concentrated in high-volume families such as `GROCERY I`.

## Dataset

The data comes from the Kaggle competition [Store Sales - Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting). It contains daily sales for 33 product families at 54 stores, from January 2013 to August 2017.

Files used in this project:

| File | Content |
| --- | --- |
| `train.csv` | Daily sales per store and product family, and the number of items on promotion |
| `stores.csv` | Store city, state, type and cluster |
| `holidays_events.csv` | National, regional and local holidays and events |
| `oil.csv` | Daily oil price (analysed in the EDA, not used in the final model) |

`transactions.csv` is not used because it is only known together with sales and would leak the target at prediction time. The competition's `test.csv` is not used either: the model is evaluated on a time-based hold-out from `train.csv`.

The data is not included in this repository. See the setup steps below for how to download it.

## Project structure

```
Store-Sales/
├── .streamlit/
│   └── config.toml          # dashboard theme
├── data/                    # raw Kaggle files and processed_data.csv (not tracked by git)
├── src/
│   ├── eda.ipynb            # analysis, cleaning, merging, feature engineering
│   ├── model.ipynb          # split, LightGBM training and evaluation
│   └── dashboard.py         # Streamlit dashboard
├── requirements.txt
└── README.md
```

## Setup and usage

Requires Python 3.10 or newer (developed on Python 3.14).

**1. Clone the repository and install dependencies**

```bash
git clone https://github.com/Vitalii-Kozmyn/Store-Sales---Time-Series-Forecasting.git
cd Store-Sales

python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS and Linux
source .venv/bin/activate

pip install -r requirements.txt
```

**2. Download the data**

Accept the competition rules on the [Kaggle competition page](https://www.kaggle.com/competitions/store-sales-time-series-forecasting), then download the files. With the Kaggle CLI (requires an API token):

```bash
kaggle competitions download -c store-sales-time-series-forecasting -p data
```

Unzip the archive into `data/` so that it contains `train.csv`, `stores.csv`, `oil.csv` and `holidays_events.csv`. You can also download the files manually from the competition's Data tab.

**3. Build the processed dataset**

Open `src/eda.ipynb` and run all cells. The last cell saves `data/processed_data.csv`. The notebooks use relative paths (`../data/`), so run them with `src/` as the working directory, which is the default in Jupyter and VS Code.

**4. Train and evaluate the model**

Run `src/model.ipynb`. With a learning rate of 0.01 and early stopping, training stops at around 4,400 trees and takes a while on the full dataset.

**5. Launch the dashboard**

Run this from the project root so that the theme in `.streamlit/config.toml` is picked up:

```bash
streamlit run src/dashboard.py
```

The dashboard needs only `data/processed_data.csv`.

## Pipeline

**Analysis and cleaning** (`src/eda.ipynb`)
- Each source table was analysed on its own. Holiday names (`description`) were dropped as sparse, oil prices were excluded because future values are unknown, and `transactions` was excluded to avoid target leakage.
- Zero sales that did not reflect demand were removed: 1 January, closed stores, days before a store or product first sold, and pairs that never sold. This removed 574,266 rows (19.1%) and cut the zero share from 31.3% to 15.0%. The remaining zeros, mostly in families with irregular demand such as `BABY CARE` and `BOOKS`, were kept as real values.
- Cities were grouped into Quito, Guayaquil and Other, because most cities have only one to three stores.
- Holidays were matched to stores by level: national holidays apply to all stores, regional ones by state, local ones by city. Transferred holidays and `Work Day` rows were excluded.

**Feature engineering** (`src/eda.ipynb`)
- Calendar: year, day, weekend flag, cyclical sine and cosine encodings of weekday, month and day of year, week of month, days to month end, payday flag.
- Holidays and events: national, regional and local holiday flags, days to and since the nearest national holiday, Christmas and New Year windows, days since the April 2016 earthquake.
- Sales history: lagged sales, rolling mean and standard deviation, and a same-weekday profile (mean and share of zeros over the previous four weeks). All history features are shifted by at least the 16-day horizon, so nothing unavailable at prediction time is used.

**Modelling** (`src/model.ipynb`)
- LightGBM regressor on `log1p(sales)` with native categorical handling for `store_nbr`, `family`, `store_type`, `cluster` and `city_grouped`.
- Several gradient-boosting models were tried during experimentation. Their quality was comparable and training took longer, so a single LightGBM model was kept.

## Dashboard

The Streamlit dashboard has four tabs:

- **Overview:** key totals, daily sales trend, top product families, and average sales by promotion and holiday status.
- **Demand patterns:** day of week and month seasonality, a store by product family heatmap, the sales distribution, and notes on how the data was prepared.
- **Forecast check:** trains a lighter LightGBM on the 180 days before the hold-out and compares actual and predicted sales on the last 30 days, with feature importance.
- **Model results:** metrics of the final notebook model against the naive baselines.

Filters for date range, city, store and product family apply to the Overview and Demand patterns tabs.

## Limitations

- Rows with structural zeros (closed stores, never-sold pairs, leading zeros) were removed before training, so the reported metrics refer to the cleaned data. At prediction time such pairs should be set to zero explicitly.
- Validation and test cover several months each, so the metrics are averages over long periods rather than errors for a single 16-day window. Errors around holidays and the April 2016 earthquake are likely higher.
- The "Forecast check" tab uses a lighter model than the final one, so its metrics differ from those in the notebook.

## Tech stack

Python, pandas, NumPy, SciPy, scikit-learn, LightGBM, Matplotlib, Seaborn, Plotly, Streamlit.

## Acknowledgements

The data belongs to Kaggle and Corporación Favorita and is subject to the competition rules. It is not redistributed in this repository.
