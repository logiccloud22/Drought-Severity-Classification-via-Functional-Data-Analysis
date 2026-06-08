import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LassoCV
from sklearn.preprocessing import StandardScaler

train = pd.read_csv("/Users/franscica/Documents/碩一/碩一下/統計學習/final_project/soil_data/train_timeseries/train_timeseries.csv")
data = train.copy()

data = data.dropna(subset=['score'])
data = data.drop_duplicates()
data['date'] = pd.to_datetime(data['date'])
data = data.set_index('date')

corr_data = data.drop(columns=['score', 'fips'], errors='ignore')
correlatio = corr_data.corr()

plt.figure(figsize=(20,20))
sns.heatmap(correlatio, annot=True, cmap="RdYlGn")
plt.show()

sample_size = min(200000, len(data))
data_sampled = data.sample(sample_size, replace=False, random_state=42)

X = data_sampled.drop(columns=['score', 'fips'], errors='ignore')
y = data_sampled['score']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

lasso = LassoCV(cv=5, random_state=42, n_jobs=-1)
lasso.fit(X_scaled, y)

coef_series = pd.Series(lasso.coef_, index=X.columns)
important_features = coef_series[coef_series != 0].sort_values(key=abs, ascending=False)

print(lasso.alpha_)
print(important_features)

plt.figure(figsize=(10, 6))
important_features.plot(kind='barh')
plt.title("LASSO Feature Selection (Non-zero Coefficients)")
plt.xlabel("Coefficient Value")
plt.gca().invert_yaxis()
plt.show()