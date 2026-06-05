import os
from joblib import dump, load
import pandas as pd

from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

os.makedirs("models", exist_ok=True)

# Load Dataset
df = pd.read_csv("data/Mall_Customers.csv")

# Features
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

# Scaling
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# GMM Model
gmm = GaussianMixture(
    n_components=5,
    random_state=42
)

gmm.fit(X_scaled)

# Save
dump(gmm, "models/gmm.pkl")
dump(scaler, "models/scaler.pkl")

print("✅ GMM Model Saved")
print("✅ Scaler Saved")