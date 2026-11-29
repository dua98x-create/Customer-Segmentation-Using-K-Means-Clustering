
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import streamlit as st

df = pd.read_csv("clustring.csv")

# find number of clusters
x = df[["age", "annual_income", "spending_score"]]

# feature scaling
scaler = StandardScaler()
x_scaled = scaler.fit_transform(x)

sse = []  # sum of square distances
k_range = range(1, 11)

for k in k_range:
    kmean = KMeans(n_clusters=k, random_state=33, n_init=10)
    kmean.fit(x_scaled)
    sse.append(kmean.inertia_)

# plot elbow curve
plt.plot(k_range, sse, marker="o")
plt.xlabel("no. of clusters")
plt.ylabel("sum of squared distances")
plt.title("elbow method")
# plt.show()

# clustering x columns
features = df[["age", "annual_income", "spending_score"]]

# initialize kmeans with 3 clusters
kmean = KMeans(n_clusters=3, random_state=33, n_init=10)

# fit the model
r = kmean.fit_predict(x_scaled)

cluster_names = {0: "weekly", 1: "promotion", 2: "daily"}

# add cluster number
df["cluster"] = r
df["cluster_name"] = df["cluster"].map(cluster_names)

print(df.head())

# visualize clusters using age and spending
plt.scatter(df["age"], df["spending_score"], c=df["cluster"])
plt.xlabel("Age")
plt.ylabel("spending_score")
plt.title("Customer Clusters")
plt.colorbar(label="cluster")
# plt.show()

# predict cluster for new customer
def clustering(age, annual_income, spending_score):
    new_customer = np.array([[age, annual_income, spending_score]])
    new_customer_scaled = scaler.transform(new_customer)
    cluster_predict = kmean.predict(new_customer_scaled)
    return cluster_predict[0]

age = 42
annual_income = 50000
spending_score = 39

predict = clustering(age, annual_income, spending_score)
print("predicted cluster", predict)

