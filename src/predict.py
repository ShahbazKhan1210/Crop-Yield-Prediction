import joblib
import pandas as pd
import numpy as np

def predict(input_dict):
    model = joblib.load("model/crop_model.pkl")

    input_df = pd.DataFrame([input_dict])

    log_prediction = model.predict(input_df)[0]

    # Convert back from log scale
    actual_prediction = np.expm1(log_prediction)

    return actual_prediction