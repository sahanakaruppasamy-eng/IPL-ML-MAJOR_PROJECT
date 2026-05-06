import pandas as pd

import os

base_path = os.path.dirname(__file__)
file_path = os.path.join(base_path, "deliveries.csv")

df = pd.read_csv(file_path)

runs = df.groupby('batter')['batsman_runs'].sum().reset_index()
runs.columns = ['Player', 'Runs']


balls = df.groupby('batter')['ball'].count().reset_index()
balls.columns = ['Player', 'Balls']

stats = pd.merge(runs, balls, on='Player')


stats['SR'] = (stats['Runs'] / stats['Balls']) * 100


fours = df[df['batsman_runs'] == 4].groupby('batter').size().reset_index(name='Fours')


sixes = df[df['batsman_runs'] == 6].groupby('batter').size().reset_index(name='Six')

stats = stats.merge(fours, left_on='Player', right_on='batter', how='left')
stats = stats.merge(sixes, left_on='Player', right_on='batter', how='left')

stats.drop(['batter_x', 'batter_y'], axis=1, inplace=True)

stats.fillna(0, inplace=True)


print(stats.head())
match_runs = df.groupby(['batter', 'match_id'])['batsman_runs'].sum().reset_index()

avg = match_runs.groupby('batter')['batsman_runs'].mean().reset_index()
avg.columns = ['Player', 'Ave']


hf = match_runs[match_runs['batsman_runs'] >= 50].groupby('batter').size().reset_index(name='HF')
hf.columns = ['Player', 'HF']

stats = stats.merge(avg, on='Player', how='left')
stats = stats.merge(hf, on='Player', how='left')

stats.fillna(0, inplace=True)


print(stats.head())
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans


features = ['Runs', 'Balls', 'SR', 'Fours', 'Six', 'Ave', 'HF']

X = stats[features]


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

import matplotlib.pyplot as plt

wcss = []

for i in range(1, 8):
    kmeans_test = KMeans(n_clusters=i, random_state=42)
    kmeans_test.fit(X_scaled)
    wcss.append(kmeans_test.inertia_)

plt.plot(range(1, 8), wcss, marker='o')
plt.title("Elbow Method")
plt.xlabel("Clusters")
plt.ylabel("WCSS")
plt.show()

kmeans = KMeans(n_clusters=3, random_state=42)
stats['Cluster'] = kmeans.fit_predict(X_scaled)

print(stats.head())
stats['Boundary%'] = ((stats['Fours']*4 + stats['Six']*6) / stats['Runs']) * 100


stats['Consistency'] = stats['Ave'] / stats['SR']

stats.fillna(0, inplace=True)

stats = stats[stats['Balls'] > 300]

features = ['Runs', 'Balls', 'SR', 'Fours', 'Six', 'Ave', 'HF', 'Boundary%', 'Consistency']

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(stats[features])

from sklearn.cluster import KMeans
kmeans = KMeans(n_clusters=3, random_state=42)
stats['Cluster'] = kmeans.fit_predict(X_scaled)

from sklearn.decomposition import PCA

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

import matplotlib.pyplot as plt

plt.scatter(X_pca[:, 0], X_pca[:, 1], c=stats['Cluster'])
plt.title("Player Clusters (PCA)")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.show()

print("\nCluster Summary:")
print(stats.groupby('Cluster')[['Runs','SR','Ave']].mean())

cluster_names = {
    0: "Elite",
    1: "Average",
    2: "Low"
}

stats['Category'] = stats['Cluster'].map(cluster_names)


print("\nTop Players:")
print(stats[['Player','Runs','SR','Ave','Category']].sort_values(by='Runs', ascending=False).head(10))
print("\n✅ FINAL DATA:")
print(stats.head())

print("\n✅ TOTAL PLAYERS:", len(stats))

stats['Boundary%'] = ((stats['Fours']*4 + stats['Six']*6) / stats['Runs'].replace(0,1)) * 100


stats['Consistency'] = stats['Ave'] / stats['SR']


stats.replace([float('inf'), -float('inf')], 0, inplace=True)
stats.fillna(0, inplace=True)


stats = stats[stats['Balls'] > 300]


features = ['Runs', 'Balls', 'SR', 'Fours', 'Six', 'Ave', 'HF', 'Boundary%', 'Consistency']

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

scaler = StandardScaler()
X_scaled = scaler.fit_transform(stats[features])

kmeans = KMeans(n_clusters=3, random_state=42)
stats['Cluster'] = kmeans.fit_predict(X_scaled)

print("\n IMPROVED CLUSTER RESULT:")
print(stats[['Player','Runs','SR','Ave','Cluster']].head()) 