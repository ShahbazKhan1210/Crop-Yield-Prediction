import pandas as pd

def load_data(path):
    return pd.read_csv(path)

def preprocess(df):
    df = df.dropna()
    X = df.drop("Yield", axis=1)
    y = df["Yield"]
    return X, y