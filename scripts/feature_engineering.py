import pandas as pd

# Load your cleaned dataset
df = pd.read_csv('data/processed/train_FD004_rul.csv')

# List sensor columns (change this if your sensors have different names)
sensor_cols = [col for col in df.columns if 'sensor' in col]

# Calculate rolling mean for last 5 cycles for each engine
for sensor in sensor_cols:
    df[f'{sensor}_roll_mean_5'] = df.groupby('engine_id')[sensor].transform(lambda x: x.rolling(window=5, min_periods=1).mean())

# Calculate difference from previous cycle
for sensor in sensor_cols:
    df[f'{sensor}_diff'] = df.groupby('engine_id')[sensor].diff().fillna(0)

# Save the new dataset with added features
df.to_csv('data/processed/train_FD004_features.csv', index=False)

print("Features added and dataset saved!")