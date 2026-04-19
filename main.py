from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('data.csv')
scaler = StandardScaler()
df[['x', 'y']] = scaler.fit_transform(df[['x', 'y']])

iforest = IsolationForest(n_estimators=100, max_samples='auto', contamination=0.1, random_state=42)
iforest.fit(df[['x', 'y']])

anomaly = iforest.predict(df[['x', 'y']])
df['anomaly'] = anomaly

print(df.head())
print(df['anomaly'].value_counts())

anomaly_df = df[df['anomaly'] == -1]
normal_df = df[df['anomaly'] == 1]

plt.figure(figsize=(10,6))
plt.scatter(normal_df['x'], normal_df['y'], c='blue', label='Normal')
plt.scatter(anomaly_df['x'], anomaly_df['y'], c='red', label='Anomaly')
plt.legend()
plt.show()

def detect_anomalies(data, contamination):
    iforest = IsolationForest(n_estimators=100, max_samples='auto', contamination=contamination, random_state=42)
    iforest.fit(data)
    anomaly = iforest.predict(data)
    return anomaly

data = pd.DataFrame({'x': np.random.normal(0, 1, 100), 'y': np.random.normal(0, 1, 100)})
anomaly = detect_anomalies(data, 0.1)

data['anomaly'] = anomaly
print(data.head())

anomaly_df = data[data['anomaly'] == -1]
normal_df = data[data['anomaly'] == 1]

plt.figure(figsize=(10,6))
plt.scatter(normal_df['x'], normal_df['y'], c='blue', label='Normal')
plt.scatter(anomaly_df['x'], anomaly_df['y'], c='red', label='Anomaly')
plt.legend()
plt.show()

class AnomalyDetector:
    def __init__(self, contamination):
        self.contamination = contamination
        self.iforest = IsolationForest(n_estimators=100, max_samples='auto', contamination=contamination, random_state=42)

    def fit(self, data):
        self.iforest.fit(data)

    def predict(self, data):
        anomaly = self.iforest.predict(data)
        return anomaly

detector = AnomalyDetector(0.1)
detector.fit(data)
anomaly = detector.predict(data)

data['anomaly'] = anomaly
print(data.head())

anomaly_df = data[data['anomaly'] == -1]
normal_df = data[data['anomaly'] == 1]

plt.figure(figsize=(10,6))
plt.scatter(normal_df['x'], normal_df['y'], c='blue', label='Normal')
plt.scatter(anomaly_df['x'], anomaly_df['y'], c='red', label='Anomaly')
plt.legend()
plt.show()