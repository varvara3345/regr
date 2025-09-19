import pandas as pd
from sklearn.model_selection import train_test_split

def load_data(train_path="../data/train.csv", test_path="../data/test.csv"):



    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    return train, test

def split_data(df, target="SalePrice", test_size=0.2, random_state=42):

    X = df.drop(target, axis=1)
    y = df[target]
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=test_size, random_state=random_state)
    return X_train, X_val, y_train, y_val
