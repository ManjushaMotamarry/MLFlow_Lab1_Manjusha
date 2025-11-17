import logging
import sys
import warnings
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature

logging.basicConfig(level=logging.WARN)
logger = logging.getLogger(__name__)


def eval_metrics(actual, pred):
    rmse = np.sqrt(mean_squared_error(actual, pred))
    mae = mean_absolute_error(actual, pred)
    r2 = r2_score(actual, pred)
    return rmse, mae, r2


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    np.random.seed(40)

    # CHANGED: Using California Housing dataset instead of Wine Quality
    from sklearn.datasets import fetch_california_housing

    data_obj = fetch_california_housing(as_frame=True)
    data = data_obj.frame


    # Split the data into training and test sets. (0.75, 0.25) split.
    train, test = train_test_split(data)

    # CHANGED: California housing target column is MedHouseVal
    train_x = train.drop(["MedHouseVal"], axis=1)
    test_x = test.drop(["MedHouseVal"], axis=1)
    train_y = train[["MedHouseVal"]]
    test_y = test[["MedHouseVal"]]


    # CHANGED: Removed alpha/l1_ratio since RF does not use them
    from sklearn.ensemble import RandomForestRegressor

    n_estimators = 200
    max_depth = 12

    with mlflow.start_run():
        # CHANGED: model
        model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=42
        )
        model.fit(train_x, train_y.values.ravel())

        predicted_qualities = model.predict(test_x)

        (rmse, mae, r2) = eval_metrics(test_y, predicted_qualities)

        print(f"RandomForest model (n_estimators={n_estimators}, max_depth={max_depth}):")
        print(f"  RMSE: {rmse}")
        print(f"  MAE: {mae}")
        print(f"  R2: {r2}")

        # CHANGED: log RF params instead of ElasticNet params
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("r2", r2)
        mlflow.log_metric("mae", mae)

        # CHANGED: model for signature + logging
        predictions = model.predict(train_x)
        signature = infer_signature(train_x, predictions)

        tracking_url_type_store = urlparse(mlflow.get_tracking_uri()).scheme

        # CHANGED: update registered model name
        
        mlflow.sklearn.log_model(model, "model", signature=signature)
        