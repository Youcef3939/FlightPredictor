import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import joblib
import os
import numpy as np
import hashlib


def hash_file(filepath):
    with open(filepath, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()
    
def train_on_dataset(fd_number, use_features=False):
    if use_features and fd_number == 4:
        data_path = f"data/processed/train_FD{fd_number:03d}_rul.csv"
    else:
        data_path = f"data/processed/train_FD{fd_number:03d}_rul.csv"
    print(f"\n=== Training on {data_path} ===")

    df = pd.read_csv(data_path)

    # Debug prints to inspect data
    print(f"Data shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    print("Sample data:")
    print(df.head())

    # Check for missing values
    print("Missing values per column:")
    print(df.isnull().sum())

    # Print feature columns before dropping target and IDs
    print("Feature columns (before dropping):")
    print([col for col in df.columns if col != "RUL"])

    # Drop target and non-feature columns
    drop_cols = ["RUL", "engine_id", "cycle"]
    X = df.drop(columns=drop_cols)
    y = df["RUL"]

    # More debug info after dropping columns
    print(f"Features shape after dropping: {X.shape}")
    print(f"Target shape: {y.shape}")

    # Check for non-numeric columns
    non_numeric = X.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_numeric:
        print(f"Warning: Non-numeric features found: {non_numeric}")

    # Split data
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    # Train model
    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train_scaled, y_train)

    # Evaluate
    y_pred = model.predict(X_val_scaled)
    rmse = np.sqrt(mean_squared_error(y_val, y_pred))
    r2 = model.score(X_val_scaled, y_val)

    print(f"Validation RMSE: {rmse:.4f}")
    print(f"Validation R^2: {r2:.4f}")

    # Save model and scaler
    os.makedirs("models", exist_ok=True)
    model_path = f"models/rul_model_FD{fd_number:03d}.pkl"
    scaler_path = f"models/scaler_FD{fd_number:03d}.pkl"

    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)

    print(f"Saved model to {model_path}")
    print(f"Saved scaler to {scaler_path}")

if __name__ == "__main__":
    for fd in range(1, 5):
        use_feat = (fd == 4)
        train_on_dataset(fd, use_features=use_feat)