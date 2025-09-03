import pandas as pd
import os

def calculate_rul(df):
    # Calculate max cycle per engine
    max_cycle_per_engine = df.groupby('engine_id')['cycle'].max().reset_index()
    max_cycle_per_engine.columns = ['engine_id', 'max_cycle']

    # Merge max cycle info back to dataframe
    df = df.merge(max_cycle_per_engine, on='engine_id', how='left')

    # Calculate RUL = max_cycle - current cycle
    df['RUL'] = df['max_cycle'] - df['cycle']

    # Drop max_cycle column as it's no longer needed
    df.drop(columns=['max_cycle'], inplace=True)

    return df

def process_fd(fd_number):
    input_path = f"data/processed/train_FD{fd_number:03d}_clean.csv"
    output_path = f"data/processed/train_FD{fd_number:03d}_rul.csv"

    print(f"Processing FD{fd_number:03d} for RUL calculation...")
    df = pd.read_csv(input_path)

    df_with_rul = calculate_rul(df)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_with_rul.to_csv(output_path, index=False)
    print(f"Saved with RUL: {output_path}")

if __name__ == "__main__":
    for fd in range(1, 5):
        process_fd(fd)
