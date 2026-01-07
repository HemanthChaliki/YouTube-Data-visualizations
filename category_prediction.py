import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import GridSearchCV

# Load the dataset
data = pd.read_csv('Global YouTube Statistics.csv', encoding='ISO-8859-1')

# Select relevant features
features = ['uploads', 'video views', 'Country']
data = data.dropna(subset=['subscribers'])  # Drop rows where subscribers are missing

# Convert categorical features (Country) into numerical using one-hot encoding
data_encoded = pd.get_dummies(data[features])

# Define target variable
target = data['subscribers']

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(data_encoded, target, test_size=0.2, random_state=42)

# Standardize the numerical features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Initialize and train the model
model = LinearRegression()
model.fit(X_train_scaled, y_train)

# Make predictions
y_pred = model.predict(X_test_scaled)

# Evaluate the model
mse = mean_squared_error(y_test, y_pred)
print(f'Mean Squared Error: {mse}')

# Use numerical features for clustering
clustering_data = data[['subscribers', 'uploads', 'video views']].dropna()

# Standardize the data
scaler = StandardScaler()
clustering_data_scaled = scaler.fit_transform(clustering_data)

# Fit the KMeans clustering model
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
clusters = kmeans.fit_predict(clustering_data_scaled)

# Add the cluster labels to the dataset
data['Cluster'] = clusters

# Visualize the clusters
plt.figure(figsize=(10, 6))
sns.scatterplot(x='subscribers', y='video views', hue='Cluster', palette='viridis', data=data)
plt.xlabel('Subscribers (in millions)')
plt.ylabel('Video Views (in billions)')
plt.title('K-Means Clustering of YouTube Channels')
plt.show()

# Select relevant features for classification
classification_features = ['uploads', 'video views', 'subscribers']

# Drop rows with missing target or feature values
data = data.dropna(subset=['category'] + classification_features)

# Encode the target variable (category) into numerical values
data['category_encoded'] = data['category'].astype('category').cat.codes

# Prepare the feature matrix and target vector
X = data[classification_features]
y = data['category_encoded']

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize the model
rf_model = RandomForestClassifier(random_state=42)

# Train the model
rf_model.fit(X_train, y_train)

# Make predictions
y_pred = rf_model.predict(X_test)

# Evaluate the model
print(classification_report(y_test, y_pred))

# Calculate feature importance
importances = rf_model.feature_importances_
feature_names = classification_features

# Plot feature importances
plt.figure(figsize=(8, 6))
plt.barh(feature_names, importances, color='lightgreen')
plt.xlabel('Importance')
plt.title('Feature Importance for Predicting YouTube Category')
plt.show()

# Example: Hyperparameter tuning for Random Forest
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5],
}

grid_search = GridSearchCV(estimator=rf_model, param_grid=param_grid, cv=3, scoring='accuracy')
grid_search.fit(X_train, y_train)

print(f'Best Parameters: {grid_search.best_params_}')
print(f'Best Cross-Validation Score: {grid_search.best_score_}')
