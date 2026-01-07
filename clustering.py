import pandas as pd
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

# Load the dataset
data = pd.read_csv('Global YouTube Statistics.csv', encoding='ISO-8859-1')

# Use numerical features
clustering_data = data[['subscribers', 'uploads', 'video views']].dropna()

# Standardize
scaler = StandardScaler()
clustering_data_scaled = scaler.fit_transform(clustering_data)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
clusters = kmeans.fit_predict(clustering_data_scaled)

# Add the cluster labels
data['Cluster'] = clusters

plt.figure(figsize=(10, 6))
sns.scatterplot(x='subscribers', y='video views', hue='Cluster', palette='viridis', data=data)
plt.xlabel('Subscribers (in millions)')
plt.ylabel('Video Views (in billions)')
plt.title('K-Means Clustering of YouTube Channels')
plt.show()
