# Prague Apartment Price Prediction

The goal of this project is to predict apartment prices in Prague using machine learning. I use information about the apartments, their location and nearby amenities to compare several regression models and find which one predicts prices best.

## Data and analysis
# Prague Apartment Price Prediction

A Jupyter notebook (`prague_apartment_prices.ipynb`) that predicts apartment prices in Prague from listing data. It covers exploratory analysis, district assignment from GPS coordinates, feature engineering, a comparison of several regression models, and generation of a prediction file for an unseen test set.

Models are compared on a holdout split using **MAPE** (mean absolute percentage error).

## Input files

Place these in the same directory as the notebook:

| File | Description |
|---|---|
| `appartments_train.csv` | Labelled listings, including the target `price` (CZK). |
| `appartments_test.csv` | Unlabelled listings to predict. |
| `prague_districts.geojson` | Boundaries of the 57 Prague districts. Downloaded automatically from the IPR Praha ArcGIS service on first run if missing. |


### Main variables

`layout`, `area`, `floor`, `total_floors`, `construction`, `condition`, `ownership`, `cellar_area`, `balcony_area`, `elevator`, `parking` ,`poi_*_count` and `poi_*_nearest` columns (nearby doctors, leisure, schools, public transport, grocery shops, restaurants). `id`, `address`, `text`, `first_seen` and `last_seen` are not used as predictors. 

## Output

- `results.csv` with columns `id` and `price` (predicted price in CZK), written by the last section.

## Notebook structure

1. **Setup and data loading** – imports, paths, settings (`RANDOM_STATE = 42`, `TEST_SIZE = 0.2`).
2. **Exploratory data analysis** – missing values, duplicate removal, price distribution (raw and log), price vs. area and layout, correlations.
3. **Districts** – downloads and loads district polygons, assigns each listing to a district by a spatial join, shows per-district statistics (median price and price per m²) and a map.
4. **Feature engineering** – `distance_to_center` (haversine, km), `rooms`, `has_kitchenette`, `area_per_room`, `poi_total_count`, `poi_mean_distance`, `near_transport` (nearest stop within 300 m).
5. **Train/test split** – random 80/20 holdout. Rows with a missing or non-positive price are dropped. Imputation and encoding are fitted on the training part inside pipelines.
6. **Models**
   - Gamma GLM with log link (baseline; log area, distance to centre, layout, condition, construction, ownership, optionally district)
   - Gradient boosting (scikit-learn)
   - LightGBM
   - CatBoost (native categorical handling)
   - TabPFN (fitted on log price)
7. **Model comparison** – MAPE, MdAPE and MAE on the holdout, bar chart, predicted-vs-actual plots.
8. **Submission** – picks the model with the lowest holdout MAPE, refits it on all labelled data, predicts the test set, validates the output (unique ids, finite and positive prices) and saves `results.csv`.

## Requirements

Python packages used in the notebook:

```
numpy pandas matplotlib seaborn scikit-learn
geopandas requests plotly folium branca
lightgbm catboost tabpfn
```

## How to run

```bash
pip install numpy pandas matplotlib seaborn scikit-learn geopandas requests plotly folium branca lightgbm catboost tabpfn
jupyter notebook prague_apartment_prices.ipynb
```

The dataset contains 5,000 apartments with 32 original variables, including apartment size, layout, condition, ownership, GPS coordinates and nearby facilities.

In the notebook, I explore the data, check missing values, analyse price distributions and compare prices across Prague districts. I also create an interactive map to visualize apartment prices and their locations.

Some additional features are created, such as distance to the city centre, area per room, district and access to public transport.

## Models and results

I use an 80/20 train-validation split and compare the models using Mean Absolute Percentage Error (MAPE). Lower MAPE means better predictions.

| Model | MAPE |
| --- | ---: |
| Gamma GLM | 12.72% |
| Gradient Boosting | 11.61% |
| LightGBM | 10.87% |
| CatBoost | 10.27% |
| **TabPFN** | **9.08%** |

TabPFN performed best, with an average absolute percentage error of 9.08%. Unlike the other models, it was trained on log-transformed prices, which were converted back to CZK for evaluation.

## How to run

1. Install the required Python packages:

   ```bash
   pip install jupyter numpy pandas matplotlib seaborn scikit-learn geopandas shapely folium branca requests plotly lightgbm catboost tabpfn torch
   ```

2. Place `appartments_train.csv`, `appartments_test.csv` and the required district boundary files next to the notebook.
3. Open `prague_apartment_prices.ipynb` and run the cells in order. TabPFN may require a [Prior Labs](https://ux.priorlabs.ai/) account and API token.

The final part of the notebook is intended to retrain the best model on all labelled data and save the predicted prices to `results.csv`. This submission step has not yet been verified.

## Possible improvements

- Tune model hyperparameters.
- Use cross-validation to check model performance more reliably.
- Improve predictions for expensive apartments.
- Include information from apartment descriptions.
