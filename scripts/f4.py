import pandas as pd
import joblib
import os

def predict_rul(fd_num, test_data_path):
    # Load model & scaler
    model_path = f"models/rul_model_FD{fd_num:03d}.pkl"
    scaler_path = f"models/scaler_FD{fd_num:03d}.pkl"
    print(f"Loading model from {model_path} and scaler from {scaler_path}")
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)

    # Load test data
    df_test = pd.read_csv(test_data_path)
    print(f"Loading test data from {test_data_path}")
    print(f"Test data shape: {df_test.shape}")

    # Select feature columns (just the clean sensors)
    if fd_num == 4:
        feature_cols = [col for col in df_test.columns if "sensor" in col or "setting" in col]
    else:
        feature_cols = [col for col in df_test.columns if "sensor" in col or "setting" in col]

    X_test = df_test[feature_cols]

    # Scale
    X_test_scaled = scaler.transform(X_test)

    # Predict RUL
    pred_rul = model.predict(X_test_scaled)

    # Save predictions
    os.makedirs("predictions", exist_ok=True)
    pred_df = pd.DataFrame({
        "Unit": df_test["engine_id"] if "engine_id" in df_test.columns else df_test["Unit"],
        "Cycle": df_test["cycle"] if "cycle" in df_test.columns else df_test["Cycle"],
        "Predicted_RUL": pred_rul
    })
    out_path = f"predictions/predictions_FD{fd_num:03d}.csv"
    pred_df.to_csv(out_path, index=False)
    print(f"Saved predictions to {out_path}")

    return pred_rul

# Run for FD004
if __name__ == "__main__":
    fd_num = 4
    test_data_path = "data/processed/test_FD004_clean.csv"
    predict_rul(fd_num, test_data_path)
