# load csv safely
import pandas as pd
import os
def load_csv(path):
    """Load a CSV file safely, ensuring it exists"""
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} does not exist.")
    return pd.read_csv(path)


# save predictions to csv
def save_predictions(pred_array, output_path, engine_ids=None):
    """Save predictions to CSV. Optionally include engine IDs"""
    import pandas as pd
    
    df = pd.DataFrame(pred_array, columns=["Predicted_RUL"])
    if engine_ids is not None:
        df.insert(0, "engine_id", engine_ids)
    df.to_csv(output_path, index=False)


# compute RMSE and R²
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np

def evaluate_rul(true_rul, pred_rul):
    """Compute RMSE and R²"""
    rmse = np.sqrt(mean_squared_error(true_rul, pred_rul))
    r2 = r2_score(true_rul, pred_rul)
    return rmse, r2


# drop unwanted columns
def drop_columns(df, cols):
    """Drop columns if they exist"""
    return df.drop(columns=[c for c in cols if c in df.columns])


# normalize or scale columns
def scale_dataframe(df, scaler):
    """Apply a fitted scaler to the dataframe"""
    return scaler.transform(df)