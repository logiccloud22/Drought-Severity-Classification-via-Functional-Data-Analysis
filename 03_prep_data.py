import pandas as pd

def load_light_data(file_path,target_columns = ['fips', 'date']):
    """Load a lightweight version of the dataset with only essential columns."""
    try:
        data = pd.read_csv(file_path, usecols=target_columns)
        print(f"Lightweight data loaded successfully from {file_path}")
        return data
    except Exception as e:
        print(f"Error loading lightweight data: {e}")
        return None

if __name__ == "__main__":
    target_soil = ['fips', 'SQ1', 'SQ2', 'SQ3', 'SQ4', 'SQ5','SQ6', 'SQ7']
    file_path_soil = "/Users/franscica/Documents/碩一/碩一下/統計學習/final_project/soil_data/soil_data.csv"  
    target_timeseries = ['fips', 'date', 'score']
    file_path = "/Users/franscica/Documents/碩一/碩一下/統計學習/final_project/soil_data/train_timeseries/train_timeseries.csv"      
    data = load_light_data(file_path, target_columns=target_timeseries)
    print(data.head())
    print(data.info())
    print(data.describe())
    data_soil = load_light_data(file_path_soil, target_columns=target_soil)
    print(data_soil.head())
    print(data_soil.info())
    print(data_soil.describe())