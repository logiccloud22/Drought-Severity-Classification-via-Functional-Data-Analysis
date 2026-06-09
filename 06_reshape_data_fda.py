import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from tqdm import tqdm
import os

def process_fda_data_chunked(timeseries_path, soil_df, output_filename, chunk_size=50000):
    print(f"Processing: {output_filename}...")
    ts_data = pd.read_csv(timeseries_path)
    ts_data['date'] = pd.to_datetime(ts_data['date'])
    ts_data = ts_data.sort_values(['fips', 'date']).reset_index(drop=True)
    
    target_rows = ts_data.dropna(subset=['score']).copy()
    target_rows = target_rows.sort_values(['fips', 'date'])
    
    grouped = ts_data.groupby('fips')
    
    results = []
    
    # 如果檔案已經存在，先刪除乾淨，避免重複疊加
    if os.path.exists(output_filename):
        os.remove(output_filename)
    
    # 顯示進度條
    for i, (idx, row) in tqdm(enumerate(target_rows.iterrows()), total=len(target_rows)):
        curr_fips, curr_date = row['fips'], row['date']
        history = grouped.get_group(curr_fips)
        past_90 = history[history['date'] <= curr_date].tail(90)
        
        # 確保歷史資料滿 90 天
        if len(past_90) < 90: continue
            
        t2m_90 = past_90['T2M_MAX'].tolist()
        ws50_90 = past_90['WS50M'].tolist()
        prectot_90 = past_90['PRECTOT'].tolist()
        
        record = {'fips': curr_fips, 'date': curr_date, 'score': row['score']}
        
        for j in range(90):
            record[f'T2M_{j+1}'] = t2m_90[j]
            record[f'WS50_{j+1}'] = ws50_90[j]
            record[f'PRECTOT_{j+1}'] = prectot_90[j]
            
        results.append(record)
        
        # ==========================================
        # 記憶體救星：滿 50,000 筆就寫入 CSV 並清空 RAM
        # ==========================================
        if len(results) >= chunk_size:
            df_chunk = pd.DataFrame(results)
            final_chunk = pd.merge(df_chunk, soil_df[['fips', 'SQ_pca']], on='fips', how='left')
            
            # 附加模式 (mode='a') 寫入 CSV。如果是第一批，寫入標題 (header)
            final_chunk.to_csv(output_filename, mode='a', header=not os.path.exists(output_filename), index=False)
            
            # 清空 list，釋放記憶體！
            results = [] 

    # 迴圈結束後，把剩下的尾數也寫入 CSV
    if len(results) > 0:
        df_chunk = pd.DataFrame(results)
        final_chunk = pd.merge(df_chunk, soil_df[['fips', 'SQ_pca']], on='fips', how='left')
        final_chunk.to_csv(output_filename, mode='a', header=not os.path.exists(output_filename), index=False)

    print(f"-> Saved {output_filename} successfully!\n")

if __name__ == "__main__":
    print("Preparing Soil Data...")
    soil = pd.read_csv("soil_data/soil_data.csv")
    sq_cols = [col for col in soil.columns if col.startswith('SQ')]
    soil['SQ_pca'] = PCA(n_components=1).fit_transform(soil[sq_cols])

    base_path = "soil_data/"
    
    # 執行分批處理版本
    process_fda_data_chunked(base_path + "train_timeseries/train_timeseries.csv", soil, "fda_train.csv")
    process_fda_data_chunked(base_path + "validation_timeseries/validation_timeseries.csv", soil, "fda_val.csv")
    process_fda_data_chunked(base_path + "test_timeseries/test_timeseries.csv", soil, "fda_test.csv")