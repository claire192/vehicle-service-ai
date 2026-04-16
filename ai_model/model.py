import os
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

base_dir = os.path.dirname(__file__)
file_path = os.path.join(base_dir, "..", "dataset", "vehicles.csv")

data = pd.read_csv(file_path)

# 🚨 CREATE FAKE TARGET COLUMN (IMPORTANT FIX)
data['next_service_km'] = (
    data['current_mileage'] + 2000 - (data['months_since_service'] * 100)
)

X = data[['current_mileage', 'last_service', 'months_since_service', 'avg_monthly_km']]
y = data['next_service_km']

model = RandomForestRegressor()
model.fit(X, y)