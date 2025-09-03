import numpy as np
import pandas as pd

# Load your predictions and test data
pred_rul = np.loadtxt("predictions/predictions_FD004.csv", skiprows=1, delimiter=',', usecols=1)
test_df = pd.read_csv("data/processed/test_FD004_clean.csv")

# Extract engine IDs
engine_ids = test_df['engine_id'].values  # or 'Unit' if column named differently

# Aggregate: take the last cycle prediction for each engine
unique_engines = np.unique(engine_ids)
pred_rul_per_engine = []

for eng in unique_engines:
    engine_preds = pred_rul[engine_ids == eng]
    pred_rul_per_engine.append(engine_preds[-1])  # last cycle prediction

pred_rul_per_engine = np.array(pred_rul_per_engine)

# Save aggregated predictions
pd.DataFrame({'Engine': unique_engines, 'Predicted_RUL': pred_rul_per_engine})\
    .to_csv('predictions/predictions_FD004_aggregated.csv', index=False)

print("Aggregated predictions saved! Shape:", pred_rul_per_engine.shape)
