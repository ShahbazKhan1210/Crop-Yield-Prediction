from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error
import pandas as pd
import numpy as np
import joblib
import os


def train():
    df = pd.read_csv("data/crop_yield.csv")
    df = df.dropna()

    # Drop leakage columns
    df = df.drop(["Production", "Crop_Year"], axis=1)

    # 🔥 Log transform target
    df["Yield_log"] = np.log1p(df["Yield"])

    X = df.drop(["Yield", "Yield_log"], axis=1)
    y = df["Yield_log"]

    # Identify column types
    categorical_cols = X.select_dtypes(include=["object"]).columns
    numerical_cols = X.select_dtypes(exclude=["object"]).columns

    # Preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ]
    )

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(random_state=42))
    ])

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train
    model.fit(X_train, y_train)

    # Predict (log scale)
    y_pred_log = model.predict(X_test)

    # Convert back to original scale
    y_pred = np.expm1(y_pred_log)
    y_actual = np.expm1(y_test)

    # Metrics on original scale
    r2 = r2_score(y_actual, y_pred)
    mae = mean_absolute_error(y_actual, y_pred)

    # Ensure model folder exists
    os.makedirs("model", exist_ok=True)

    joblib.dump(model, "model/crop_model.pkl")
    joblib.dump({"r2": r2, "mae": mae}, "model/metrics.pkl")

    print("✅ Model trained & saved successfully!")
    print(f"R2 Score: {r2:.3f}")
    print(f"MAE: {mae:.3f}")


if __name__ == "__main__":
    train()