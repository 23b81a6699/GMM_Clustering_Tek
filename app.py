import streamlit as st
import pandas as pd
import numpy as np
import joblib

from sklearn.metrics import silhouette_score

import plotly.express as px

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------

st.set_page_config(
    page_title="Gaussian Mixture Model",
    page_icon="🎯",
    layout="wide"
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------
st.markdown("""
<style>

/* Background */

.stApp {
    background: linear-gradient(
        135deg,
        #0f172a,
        #1e293b,
        #312e81
    );
}

/* Main Title */

.title {
    font-size: 48px;
    font-weight: 800;
    text-align: center;
    background: linear-gradient(
        90deg,
        #38bdf8,
        #818cf8,
        #c084fc
    );
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

/* Subtitle */

.subtitle {
    text-align: center;
    font-size: 18px;
    color: #d1d5db;
    margin-bottom: 20px;
}

/* Glass Cards */

.glass-card {
    background: rgba(255,255,255,0.08);
    backdrop-filter: blur(12px);
    border-radius: 20px;
    padding: 20px;
    border: 1px solid rgba(255,255,255,0.15);
    box-shadow: 0 8px 32px rgba(0,0,0,0.3);
}

/* Sidebar */

section[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #111827,
        #1f2937
    );
}

/* Buttons */

.stButton > button {
    background: linear-gradient(
        90deg,
        #8b5cf6,
        #3b82f6
    );
    color: white;
    border-radius: 12px;
    border: none;
    height: 50px;
    width: 100%;
    font-size: 16px;
    font-weight: bold;
    transition: 0.3s;
}

.stButton > button:hover {
    transform: scale(1.03);
}

/* Metrics */

[data-testid="metric-container"] {
    background: rgba(255,255,255,0.08);
    border: 1px solid rgba(255,255,255,0.15);
    padding: 15px;
    border-radius: 18px;
    backdrop-filter: blur(10px);
}

/* Tables */

[data-testid="stDataFrame"] {
    border-radius: 15px;
    overflow: hidden;
}

/* Expander */

.streamlit-expanderHeader {
    font-size: 18px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD FILES
# --------------------------------------------------

gmm = joblib.load("models/gmm.pkl")
scaler = joblib.load("models/scaler.pkl")

df = pd.read_csv("data/Mall_Customers.csv")

X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

X_scaled = scaler.transform(X)

labels = gmm.predict(X_scaled)

df["Cluster"] = labels

# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown(
    """
    <div class='glass-card'>
        <p class='title'>
            🎯 Gaussian Mixture Model
        </p>

        <p class='subtitle'>
            Probabilistic Customer Segmentation Dashboard
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

st.divider()

# --------------------------------------------------
# SIDEBAR INPUTS
# --------------------------------------------------

st.sidebar.header("Customer Details")

income = st.sidebar.slider(
    "Annual Income (k$)",
    10,
    150,
    60
)

score_input = st.sidebar.slider(
    "Spending Score",
    1,
    100,
    50
)

# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

if st.sidebar.button("Predict Cluster"):

    sample = np.array([
        [income, score_input]
    ])

    sample_scaled = scaler.transform(sample)

    predicted_cluster = gmm.predict(
        sample_scaled
    )[0]

    probabilities = gmm.predict_proba(
        sample_scaled
    )[0]

    cluster_names = {
        0:"💰 High Value Customers",
        1:"🛍 Frequent Buyers",
        2:"🏦 Premium Card Holders",
        3:"📈 Active Spenders",
        4:"⭐ Elite Customers"
    }

    st.markdown(
            f"""
            <div style="
            background:linear-gradient(
                135deg,
                #8b5cf6,
                #3b82f6
            );
            padding:25px;
            border-radius:20px;
            text-align:center;
            box-shadow:0px 10px 25px rgba(0,0,0,0.3);
            ">

            <h1 style="color:white;">
                🎯 Cluster {predicted_cluster}
            </h1>

            <h2 style="color:white;">
                {cluster_names.get(predicted_cluster)}
            </h2>

            <p style="color:white;">
                Predicted using Gaussian Mixture Model
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.subheader(
        "Cluster Membership Probability"
    )

    prob_df = pd.DataFrame({
        "Cluster": [
            f"Cluster {i}"
            for i in range(len(probabilities))
        ],
        "Probability": probabilities
    })

    st.dataframe(
        prob_df,
        use_container_width=True
    )

# --------------------------------------------------
# METRICS
# --------------------------------------------------

c1,c2,c3 = st.columns(3)

with c1:
    st.metric(
        "Customers",
        len(df)
    )

with c2:
    st.metric(
        "Clusters",
        len(np.unique(labels))
    )

with c3:
    st.metric(
        "Average Income",
        round(
            df["Annual Income (k$)"].mean(),
            2
        )
    )

# --------------------------------------------------
# CLUSTER VISUALIZATION
# --------------------------------------------------

st.subheader(
    "📊 Customer Segments"
)

fig = px.scatter(
    df,
    x="Annual Income (k$)",
    y="Spending Score (1-100)",
    color="Cluster",
    template="plotly_dark",
    title="GMM Customer Segmentation"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# --------------------------------------------------
# CLUSTER DISTRIBUTION
# --------------------------------------------------

st.subheader(
    "📈 Cluster Distribution"
)

cluster_counts = df["Cluster"].value_counts()

fig2 = px.bar(
    x=cluster_counts.index.astype(str),
    y=cluster_counts.values,
    labels={
        "x":"Cluster",
        "y":"Customers"
    },
    template="plotly_dark"
)

st.plotly_chart(
    fig2,
    use_container_width=True
)

# --------------------------------------------------
# DATASET
# --------------------------------------------------

st.subheader(
    "📋 Dataset Preview"
)

st.dataframe(
    df.head(20),
    use_container_width=True
)

# --------------------------------------------------
# SCORE
# --------------------------------------------------

score = silhouette_score(
    X_scaled,
    labels
)

st.markdown("---")

st.markdown(
f"""
<div style="
background:linear-gradient(
90deg,#6A11CB,#2575FC);
padding:15px;
border-radius:12px;
text-align:center;
">

<h2 style="color:white;">
📊 Silhouette Score : {score:.4f}
</h2>

</div>
""",
unsafe_allow_html=True
)

with st.expander(
    "📘 What is Silhouette Score?"
):

    st.write(f"""
Silhouette Score measures how well the clusters are separated.

🟢 0.70 - 1.00 → Excellent

🟡 0.50 - 0.70 → Good

🟠 0.25 - 0.50 → Fair

🔴 Below 0.25 → Poor

Current Score: {score:.4f}
""")

with st.expander(
    "🎯 What makes GMM different?"
):

    st.write("""
Unlike K-Means, GMM does not assign
customers strictly to one cluster.

Instead, it calculates the probability
that a customer belongs to each cluster.

This makes GMM more flexible and better
for overlapping customer groups.
""")