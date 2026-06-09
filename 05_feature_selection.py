import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LassoCV
from sklearn.preprocessing import StandardScaler

train = pd.read_csv("/Users/franscica/Documents/碩一/碩一下/統計學習/final_project/soil_data/train_timeseries/train_timeseries.csv")
soil = pd.read_csv("/Users/franscica/Documents/碩一/碩一下/統計學習/final_project/soil_data/soil_data.csv")

data = pd.merge(train, soil, on='fips', how='left')
data = data.dropna(subset=['score'])
data = data.drop_duplicates()
data['date'] = pd.to_datetime(data['date'])
data = data.set_index('date')

sample_size = min(200000, len(data))
data_sampled = data.sample(sample_size, replace=False, random_state=42)

y = data_sampled['score']
cols_weather = train.columns.drop(['date', 'fips', 'score'], errors='ignore')
cols_soil = soil.columns.drop(['fips'], errors='ignore')
cols_all = cols_weather.tolist() + cols_soil.tolist()

plt.figure(figsize=(16, 14))
sns.heatmap(data_sampled[cols_weather].corr(), annot=True, cmap="RdYlGn", fmt=".2f", annot_kws={"size": 10})
plt.title("Meteorological Features Correlation Heatmap", fontsize=16)
plt.tight_layout()
plt.show()

plt.figure(figsize=(24, 22))
sns.heatmap(data_sampled[cols_soil].corr(), annot=True, cmap="RdYlGn", fmt=".2f", annot_kws={"size": 8})
plt.title("Soil Features Correlation Heatmap", fontsize=16)
plt.tight_layout()
plt.show()

def run_lasso(X, y):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    lasso = LassoCV(cv=5, random_state=42, n_jobs=-1)
    lasso.fit(X_scaled, y)
    coef = pd.Series(lasso.coef_, index=X.columns)
    return coef[coef != 0].sort_values(key=abs, ascending=False), lasso.alpha_

imp_weather, alpha_w = run_lasso(data_sampled[cols_weather], y)
imp_soil, alpha_s = run_lasso(data_sampled[cols_soil], y)
imp_all, alpha_a = run_lasso(data_sampled[cols_all], y)

fig, axes = plt.subplots(1, 3, figsize=(24, 8))

imp_weather.head(15).plot(kind='barh', ax=axes[0], color='skyblue')
axes[0].set_title("1. Pure Meteorological (Top 15)", fontsize=14)
axes[0].set_xlabel("Coefficient Value")
axes[0].invert_yaxis()

imp_soil.head(15).plot(kind='barh', ax=axes[1], color='sandybrown')
axes[1].set_title("2. Pure Soil (Top 15)", fontsize=14)
axes[1].set_xlabel("Coefficient Value")
axes[1].invert_yaxis()

imp_all.head(20).plot(kind='barh', ax=axes[2], color='seagreen')
axes[2].set_title("3. Soil + Meteorological (Top 20)", fontsize=14)
axes[2].set_xlabel("Coefficient Value")
axes[2].invert_yaxis()

plt.tight_layout()
plt.show()

print(f"Alpha - Weather: {alpha_w:.5f} | Soil: {alpha_s:.5f} | All: {alpha_a:.5f}")