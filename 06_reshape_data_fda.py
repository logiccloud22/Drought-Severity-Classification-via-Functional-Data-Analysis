import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from tqdm import tqdm

def process_fda_data(timeseries_path, soil_df, output_filename, sample_size=None):
    print(f"Processing: {output_filename}...")
    ts_data = pd.read_csv(timeseries_path)
    ts_data['date'] = pd.to_datetime(ts_data['date'])
    ts_data = ts_data.sort_values(['fips', 'date']).reset_index(drop=True)
    
    target_rows = ts_data.dropna(subset=['score']).copy()
    if sample_size and len(target_rows) > sample_size:
        target_rows = target_rows.sample(sample_size, random_state=42)
    target_rows = target_rows.sort_values(['fips', 'date'])
    
    results = []
    grouped = ts_data.groupby('fips')
    
    for _, row in tqdm(target_rows.iterrows(), total=len(target_rows)):
        curr_fips, curr_date = row['fips'], row['date']
        history = grouped.get_group(curr_fips)
        past_90 = history[history['date'] <= curr_date].tail(90)
        
        if len(past_90) < 90: continue
            
        t2m_90, ws50_90 = past_90['T2M_MAX'].tolist(), past_90['WS50M'].tolist()
        record = {'fips': curr_fips, 'date': curr_date, 'score': row['score']}
        
        for i in range(90):
            record[f'T2M_{i+1}'] = t2m_90[i]
            record[f'WS50_{i+1}'] = ws50_90[i]
            
        results.append(record)

    df_out = pd.DataFrame(results)
    final_data = pd.merge(df_out, soil_df[['fips', 'SQ_pca']], on='fips', how='left')
    final_data.to_csv(output_filename, index=False)
    print(f"-> Saved {output_filename} ({len(final_data)} rows)\n")

if __name__ == "__main__":
    # 1. Load and prepare Soil Data (Static)
    print("Preparing Soil Data...")
    soil = pd.read_csv("soil_data/soil_data.csv")
    sq_cols = [col for col in soil.columns if col.startswith('SQ')]
    soil['SQ_pca'] = PCA(n_components=1).fit_transform(soil[sq_cols])

    # 2. Process Train, Validation, and Test datasets
    base_path = "soil_data/"
    
    process_fda_data(base_path + "train_timeseries/train_timeseries.csv", soil, "fda_train.csv", sample_size=5000)
    process_fda_data(base_path + "validation_timeseries/validation_timeseries.csv", soil, "fda_val.csv", sample_size=2000)
    process_fda_data(base_path + "test_timeseries/test_timeseries.csv", soil, "fda_test.csv", sample_size=2000)