import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score

# Loop through all datasets FD001–FD004
for fd_num in range(1, 4):
    # Load predictions
    pred_file = f"predictions/predictions_FD{fd_num:03d}.csv"
    
    try:
        pred_df = pd.read_csv(pred_file)
        # If the CSV has a column named 'Predicted_RUL', use it, otherwise take first column
        if 'Predicted_RUL' in pred_df.columns:
            pred_rul = pred_df['Predicted_RUL'].values
        else:
            pred_rul = pred_df.iloc[:, 0].values  # first column
    except Exception:
        # fallback: no header
        pred_rul = pd.read_csv(pred_file, header=None).values.flatten()

    # Load true RUL
    true_file = f"data/raw/RUL_FD{fd_num:03d}.txt"
    true_rul = np.loadtxt(true_file)

    # Aggregate predictions if needed
    if len(pred_rul) != len(true_rul):
        # simple aggregation: take last prediction per unit (like FD004)
        pred_rul_agg = []
        unit_ids = np.unique(range(1, len(true_rul)+1))
        for uid in unit_ids:
            pred_rul_agg.append(pred_rul[-1])  # or implement proper aggregation logic
        pred_rul = np.array(pred_rul_agg)

    # Evaluate
    rmse = np.sqrt(mean_squared_error(true_rul, pred_rul))
    r2 = r2_score(true_rul, pred_rul)
    
    print(f"FD{fd_num:03d} -> RMSE: {rmse:.3f}, R^2: {r2:.3f}")
