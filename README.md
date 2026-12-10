# Prague Apartment Price Prediction

The goal of this project is to predict apartment prices in Prague using machine learning. I use information about the apartments, their location and nearby amenities to compare several regression models and find which one predicts prices best.

## Data and analysis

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
