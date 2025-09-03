import argparse
import pandas as pd
import joblib
import os
import sys
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np

def predict_rul(fd_num, test_data_path, use_features=False):
    model_path = f"models/rul_model_FD00{fd_num}.pkl"
    scaler_path = f"models/scaler_FD00{fd_num}.pkl"

    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        print(f"Model or scaler not found for FD00{fd_num}")
        sys.exit(1)

    print(f"Loading model from {model_path} and scaler from {scaler_path}")
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)

    print(f"Loading test data from {test_data_path}")
    df_test = pd.read_csv(test_data_path)
    print(f"Test data shape: {df_test.shape}")

    # Define feature columns based on fd_num and whether we use engineered features
    if fd_num == 1:
        if use_features:
            feature_cols = ['engine_id', 'cycle', 'setting_1', 'setting_2', 'setting_3',
                            'sensor_2', 'sensor_3', 'sensor_4', 'sensor_5', 'sensor_6',
                            'sensor_7', 'sensor_8', 'sensor_9', 'sensor_11', 'sensor_12',
                            'sensor_13', 'sensor_14', 'sensor_15', 'sensor_16', 'sensor_17',
                            'sensor_20', 'sensor_21']
        else:
            feature_cols = ['engine_id', 'cycle', 'setting_1', 'setting_2', 'setting_3',
                            'sensor_2', 'sensor_3', 'sensor_4', 'sensor_5', 'sensor_6',
                            'sensor_7', 'sensor_8', 'sensor_9', 'sensor_11', 'sensor_12',
                            'sensor_13', 'sensor_14', 'sensor_15', 'sensor_16', 'sensor_17',
                            'sensor_20', 'sensor_21']

    elif fd_num == 2:
        if use_features:
            feature_cols = ['engine_id', 'cycle', 'setting_1', 'setting_2', 'setting_3',
                            'sensor_1', 'sensor_2', 'sensor_3', 'sensor_4', 'sensor_5',
                            'sensor_6', 'sensor_7', 'sensor_8', 'sensor_9', 'sensor_10',
                            'sensor_11', 'sensor_12', 'sensor_13', 'sensor_14', 'sensor_15',
                            'sensor_16', 'sensor_17', 'sensor_18', 'sensor_19', 'sensor_20',
                            'sensor_21']
        else:
            feature_cols = ['engine_id', 'cycle', 'setting_1', 'setting_2', 'setting_3',
                            'sensor_1', 'sensor_2', 'sensor_3', 'sensor_4', 'sensor_5',
                            'sensor_6', 'sensor_7', 'sensor_8', 'sensor_9', 'sensor_10',
                            'sensor_11', 'sensor_12', 'sensor_13', 'sensor_14', 'sensor_15',
                            'sensor_16', 'sensor_17', 'sensor_18', 'sensor_19', 'sensor_20',
                            'sensor_21']

    elif fd_num == 3:
        if use_features:
            feature_cols = ['engine_id', 'cycle', 'setting_1', 'setting_2', 'setting_3',
                            'sensor_2', 'sensor_3', 'sensor_4', 'sensor_5', 'sensor_6',
                            'sensor_7', 'sensor_8', 'sensor_9', 'sensor_10', 'sensor_11',
                            'sensor_12', 'sensor_13', 'sensor_14', 'sensor_15', 'sensor_16',
                            'sensor_17', 'sensor_20', 'sensor_21']
        else:
            feature_cols = ['engine_id', 'cycle', 'setting_1', 'setting_2', 'setting_3',
                            'sensor_2', 'sensor_3', 'sensor_4', 'sensor_5', 'sensor_6',
                            'sensor_7', 'sensor_8', 'sensor_9', 'sensor_10', 'sensor_11',
                            'sensor_12', 'sensor_13', 'sensor_14', 'sensor_15', 'sensor_16',
                            'sensor_17', 'sensor_20', 'sensor_21']

    elif fd_num == 4:
        # Full engineered feature list including roll means and diffs for FD004
        feature_cols = ['setting_1', 'setting_2', 'setting_3',
                'sensor_1', 'sensor_2', 'sensor_3', 'sensor_4', 'sensor_5',
                'sensor_6', 'sensor_7', 'sensor_8', 'sensor_9', 'sensor_10',
                'sensor_11', 'sensor_12', 'sensor_13', 'sensor_14', 'sensor_15',
                'sensor_16', 'sensor_17', 'sensor_18', 'sensor_19', 'sensor_20',
                'sensor_21']
    else:
        print("Invalid FD number. Must be 1, 2, 3, or 4.")
        sys.exit(1)

    # Ensure feature columns exist in the test data
    missing_cols = [col for col in feature_cols if col not in df_test.columns]
    if missing_cols:
        print(f"Missing columns in test data: {missing_cols}")
        sys.exit(1)

    X_test = df_test[feature_cols]

    # Drop non-feature columns before scaling (if necessary)
    # For example, drop engine_id and cycle if model was not trained with them
    # But since scaler/model expect these, keep them as is

    # Scale features
    X_test_scaled = scaler.transform(X_test)

    # Predict RUL
    y_pred = model.predict(X_test_scaled)

    # Print some sample predictions
    print("Sample predictions:", y_pred[:10])

    # If RUL available, compute metrics
    if 'RUL' in df_test.columns:
        y_true = df_test['RUL'].values
        rmse = mean_squared_error(y_true, y_pred, squared=False)
        r2 = r2_score(y_true, y_pred)
        print(f"Test RMSE: {rmse:.4f}")
        print(f"Test R^2: {r2:.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict RUL for given FD dataset")
    parser.add_argument("fd_num", type=int, choices=[1, 2, 3, 4], help="FD dataset number (1-4)")
    parser.add_argument("test_path", type=str, help="Path to test CSV file")
    parser.add_argument("--use_features", action="store_true", help="Use engineered features")
    args = parser.parse_args()

    predict_rul(args.fd_num, args.test_path, use_features=args.use_features)
