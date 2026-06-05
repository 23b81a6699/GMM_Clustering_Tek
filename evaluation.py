import pandas as pd
from joblib import dump, load

from sklearn.metrics import silhouette_score

df = pd.read_csv("data/Mall_Customers.csv")

X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

scaler = load("models/scaler.pkl")

X_scaled = scaler.transform(X)

gmm = load("models/gmm.pkl")

labels = gmm.predict(X_scaled)

score = silhouette_score(
    X_scaled,
    labels
)

print(f"Silhouette Score: {score:.4f}") 