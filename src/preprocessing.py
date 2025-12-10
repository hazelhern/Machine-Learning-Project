import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler

def load_data(path='data/product_sales.csv'):
    df = pd.read_csv(path)
    return df

def summarize_missing(df):
    missing = df.isnull().sum()
    pct = (missing / len(df)) * 100
    summary = pd.DataFrame({'missing_count': missing, 'missing_pct': pct})
    return summary

def clean_product_name(df):
    # Trim whitespace and replace empty names with "Unknown"
    df['product_name'] = df['product_name'].astype(str).str.strip()
    df.loc[df['product_name'].str.len() == 0, 'product_name'] = 'Unknown'
    return df

def impute_missing(df):
    # Strategy:
    # - product_name: fill with 'Unknown' (done above)
    # - category: fill with mode
    # - numerical: impute with median (robust to outliers)
    df = df.copy()
    if df['category'].isnull().any():
        mode_cat = df['category'].mode().iat[0]
        df['category'] = df['category'].fillna(mode_cat)
    num_cols = ['price','cost','units_sold','promotion_frequency','shelf_level','profit']
    for c in num_cols:
        if df[c].isnull().any():
            df[c] = df[c].fillna(df[c].median())
    return df

def detect_outliers_iqr(df, cols, k=1.5):
    outlier_mask = pd.DataFrame(False, index=df.index, columns=cols)
    for c in cols:
        q1 = df[c].quantile(0.25)
        q3 = df[c].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - k * iqr
        upper = q3 + k * iqr
        outlier_mask[c] = (df[c] < lower) | (df[c] > upper)
    return outlier_mask

def cap_outliers(df, cols, k=1.5):
    df = df.copy()
    for c in cols:
        q1 = df[c].quantile(0.25)
        q3 = df[c].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - k * iqr
        upper = q3 + k * iqr
        df[c] = np.where(df[c] < lower, lower, df[c])
        df[c] = np.where(df[c] > upper, upper, df[c])
    return df

def encode_category(df):
    # Keep category as categorical for grouping
    return pd.get_dummies(df, columns=['category'], drop_first=True)

def normalize_features(df, features, method='zscore'):
    df = df.copy()
    if method == 'zscore':
        scaler = StandardScaler()
    else:
        scaler = MinMaxScaler()
    df[features] = scaler.fit_transform(df[features])
    return df, scaler

def preprocess_pipeline(path='data/product_sales.csv'):
    df = load_data(path)
    df = clean_product_name(df)
    missing = summarize_missing(df)
    df = impute_missing(df)
    # handle outliers for numeric columns
    numeric_cols = ['price','cost','units_sold','promotion_frequency','shelf_level','profit']
    outlier_mask = detect_outliers_iqr(df, numeric_cols)
    df = cap_outliers(df, numeric_cols)  # capping strategy
    # normalization for clustering
    features_for_clustering = ['price','cost','units_sold','promotion_frequency','shelf_level']
    df_norm, scaler = normalize_features(df, features_for_clustering, method='zscore')
    return df, df_norm, scaler, missing, outlier_mask
