import pandas as pd

def load_data(file_path):
    """Load the dataset from a CSV file."""
    try:
        data = pd.read_csv(file_path, nrows = 1000)
        print(f"Data loaded successfully from {file_path}")
        return data
    except Exception as e:
        print(f"Error loading data: {e}")
        return None

if __name__ == "__main__":
    # file_path = "/Users/franscica/Documents/碩一/碩一下/統計學習/final_project/soil_data/soil_data.csv"  
    file_path = "/Users/franscica/Documents/碩一/碩一下/統計學習/final_project/soil_data/train_timeseries/train_timeseries.csv"      
    data = load_data(file_path)
    print(data.columns.tolist())
    print(data.head())
    print(data.info())
    print(data.describe())
    print(data['score'].value_counts())
