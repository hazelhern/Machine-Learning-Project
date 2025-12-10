import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
import joblib

def prepare_features(df, target='profit', feature_cols=None):
    if feature_cols is None:
        # by default use price, cost, units_sold, promotion_frequency, shelf_level
        feature_cols = ['price','cost','units_sold','promotion_frequency','shelf_level']
    X = df[feature_cols].values
    y = df[target].values
    return X, y, feature_cols

def train_linear(X_train, y_train):
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model

def train_polynomial(X_train, y_train, degree=2):
    poly = PolynomialFeatures(degree=degree, include_bias=False)
    Xp = poly.fit_transform(X_train)
    model = LinearRegression()
    model.fit(Xp, y_train)
    return model, poly

def evaluate_model(model, X_test, y_test, poly=None):
    if poly:
        X_test_trans = poly.transform(X_test)
    else:
        X_test_trans = X_test
    preds = model.predict(X_test_trans)
    mse = mean_squared_error(y_test, preds)
    mae = mean_absolute_error(y_test, preds)
    return {'mse': mse, 'mae': mae, 'y_true': y_test, 'y_pred': preds}

def train_and_evaluate(df, target='profit', test_size=0.3, random_state=42):
    X, y, feature_cols = prepare_features(df, target)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
    # Linear
    lin = train_linear(X_train, y_train)
    lin_metrics = evaluate_model(lin, X_test, y_test)
    # Poly degree 2
    poly_model, poly = train_polynomial(X_train, y_train, degree=2)
    poly_metrics = evaluate_model(poly_model, X_test, y_test, poly)
    results = {
        'features': feature_cols,
        'linear': lin_metrics,
        'polynomial_deg2': poly_metrics,
        'models': {'linear': lin, 'poly_model': poly_model, 'poly_transformer': poly}
    }
    return results
