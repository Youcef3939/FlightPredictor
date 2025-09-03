import pandas as pd
import os

def load_raw_data(file_path):
    column_names = [
        'engine_id', 'cycle',
        'setting_1', 'setting_2', 'setting_3',
        'sensor_1', 'sensor_2', 'sensor_3', 'sensor_4', 'sensor_5',
        'sensor_6', 'sensor_7', 'sensor_8', 'sensor_9', 'sensor_10',
        'sensor_11', 'sensor_12', 'sensor_13', 'sensor_14', 'sensor_15',
        'sensor_16', 'sensor_17', 'sensor_18', 'sensor_19', 'sensor_20',
        'sensor_21'
    ]
    df = pd.read_csv(file_path, sep='\s+', header=None, names=column_names)
    return df

def clean_data(df):
    # Fill missing values if any
    if df.isnull().sum().sum() > 0:
        df.fillna(method='ffill', inplace=True)

    # Remove sensors with zero variance
    sensor_cols = [col for col in df.columns if 'sensor' in col]
    zero_var_sensors = [col for col in sensor_cols if df[col].std() == 0]
    if zero_var_sensors:
        df.drop(columns=zero_var_sensors, inplace=True)
    return df

def save_cleaned_data(df, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Saved cleaned data to: {output_path}")

def process_file(file_type, fd_number):
    input_path = f"data/raw/{file_type}_FD{fd_number:03d}.txt"
    output_path = f"data/processed/{file_type}_FD{fd_number:03d}_clean.csv"

    print(f"Processing {file_type}_FD{fd_number:03d}...")
    df = load_raw_data(input_path)
    df_clean = clean_data(df)
    save_cleaned_data(df_clean, output_path)

if __name__ == "__main__":
    fd_range = range(1, 5)  # FD001 to FD004
    file_types = ['train', 'test']

    for fd in fd_range:
        for ftype in file_types:
            process_file(ftype, fd)
print("Data cleaning completed for all files.")

# This script processes the raw data files for the C-MAPSS dataset
# It loads the data, cleans it by filling missing values and removing sensors with zero variance