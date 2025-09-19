import pandas as pd

def select_features(df, features):

    return df[features]

def handle_missing(df):

    for col in df.select_dtypes(include="number").columns:
        df[col] = df[col].fillna(df[col].median())
    return df
