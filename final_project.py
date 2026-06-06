import kagglehub

# Download latest version
path = kagglehub.dataset_download("cdminix/us-drought-meteorological-data")

print("Path to dataset files:", path)