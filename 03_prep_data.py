import pandas as pd

def load_light_data(file_path, target_columns=['fips', 'date']):
    """Load a lightweight version of the dataset with only essential columns."""
    try:
        # Load only specified columns
        data = pd.read_csv(file_path, usecols=target_columns)
        return data
    except Exception as e:
        print(f"Error loading lightweight data: {e}")
        return None

if __name__ == "__main__":
    print("Starting data processing...")

    # Define target columns
    target_soil = ['fips', 'SQ1', 'SQ2', 'SQ3', 'SQ4', 'SQ5', 'SQ6', 'SQ7']
    file_path_soil = "/Users/franscica/Documents/碩一/碩一下/統計學習/final_project/soil_data/soil_data.csv"  
    
    # Add 'T2M_MAX' to plot the functional data
    target_timeseries = ['fips', 'date', 'score', 'T2M_MAX']
    file_path_timeseries = "/Users/franscica/Documents/碩一/碩一下/統計學習/final_project/soil_data/train_timeseries/train_timeseries.csv"      
    
    # Load data silently
    data_timeseries = load_light_data(file_path_timeseries, target_columns=target_timeseries)
    data_soil = load_light_data(file_path_soil, target_columns=target_soil)

    if data_timeseries is not None:
        # ---------------------------------------------------------
        # Task 1: Process 'score' into drought categories
        # ---------------------------------------------------------
        # Drop NaN values in score
        df_score = data_timeseries[['score']].dropna().copy()
        
        # Define bins and labels (US Drought Monitor)
        bins = [-1, 0, 1, 2, 3, 4, 5]
        labels = ['None', 'D0', 'D1', 'D2', 'D3', 'D4']
        
        # Categorize score
        df_score['drought_category'] = pd.cut(df_score['score'], bins=bins, labels=labels, right=True)
        
        # Export
        df_score.to_csv("EDA_data/score_distribution.csv", index=False)
        print("-> Exported: score_distribution.csv")

        # ---------------------------------------------------------
        # Task 2: Extract sample data for functional plots
        # ---------------------------------------------------------
        # Convert date to datetime
        data_timeseries['date'] = pd.to_datetime(data_timeseries['date'])
        
        # Select 3 specific counties (fips)
        sample_fips = [1001, 1003, 1005]
        
        # Filter data (selected counties & specific 90-day window)
        mask = (data_timeseries['fips'].isin(sample_fips)) & \
               (data_timeseries['date'] >= '2000-01-01') & \
               (data_timeseries['date'] <= '2000-03-31')
        
        df_func_sample = data_timeseries[mask].copy()
        
        # Export
        df_func_sample.to_csv("EDA_data/sample_for_R_plot.csv", index=False)
        print("-> Exported: sample_for_R_plot.csv")
        
    print("Data processing completed.")