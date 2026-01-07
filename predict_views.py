import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
data = pd.read_csv('Global YouTube Statistics.csv', encoding='ISO-8859-1')

# Select relevant features for predicting video views
features = ['subscribers', 'uploads', 'Country', 'category']
data = data.dropna(subset=['video views'])  # Drop rows where video views are missing

# Convert categorical features into numerical using one-hot encoding
data_encoded = pd.get_dummies(data[features])

# Define target variable
target = data['video views']

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(data_encoded, target, test_size=0.2, random_state=42)

# Standardize the numerical features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Training set size: {X_train.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")
print(f"Number of features: {X_train.shape[1]}")

# Train Linear Regression Model
lr_model = LinearRegression()
lr_model.fit(X_train_scaled, y_train)

# Make predictions
y_pred_lr = lr_model.predict(X_test_scaled)

# Evaluate the model
mse_lr = mean_squared_error(y_test, y_pred_lr)
mae_lr = mean_absolute_error(y_test, y_pred_lr)
r2_lr = r2_score(y_test, y_pred_lr)

print("Linear Regression Results:")
print(f'Mean Squared Error: {mse_lr:,.2f}')
print(f'Mean Absolute Error: {mae_lr:,.2f}')
print(f'R² Score: {r2_lr:.4f}')

# Train Random Forest Regressor Model
rf_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf_model.fit(X_train_scaled, y_train)

# Make predictions
y_pred_rf = rf_model.predict(X_test_scaled)

# Evaluate the model
mse_rf = mean_squared_error(y_test, y_pred_rf)
mae_rf = mean_absolute_error(y_test, y_pred_rf)
r2_rf = r2_score(y_test, y_pred_rf)

print("Random Forest Regressor Results:")
print(f'Mean Squared Error: {mse_rf:,.2f}')
print(f'Mean Absolute Error: {mae_rf:,.2f}')
print(f'R² Score: {r2_rf:.4f}')

# Compare models
comparison = pd.DataFrame({
    'Model': ['Linear Regression', 'Random Forest'],
    'MSE': [mse_lr, mse_rf],
    'MAE': [mae_lr, mae_rf],
    'R² Score': [r2_lr, r2_rf]
})

print("Model Comparison:")
print(comparison.to_string(index=False))

# Select best model based on R² score
best_model = 'Random Forest' if r2_rf > r2_lr else 'Linear Regression'
print(f"\nBest Model: {best_model}")

# Visualize predictions vs actual values for Random Forest (best model)
plt.figure(figsize=(12, 5))

# Scatter plot: Predicted vs Actual
plt.subplot(1, 2, 1)
plt.scatter(y_test, y_pred_rf, alpha=0.5, color='blue')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel('Actual Video Views (in billions)')
plt.ylabel('Predicted Video Views (in billions)')
plt.title('Random Forest: Predicted vs Actual Video Views')
plt.grid(True, alpha=0.3)

# Residual plot
plt.subplot(1, 2, 2)
residuals = y_test - y_pred_rf
plt.scatter(y_pred_rf, residuals, alpha=0.5, color='green')
plt.axhline(y=0, color='r', linestyle='--', lw=2)
plt.xlabel('Predicted Video Views (in billions)')
plt.ylabel('Residuals')
plt.title('Residual Plot')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Feature importance for Random Forest
feature_importance = pd.DataFrame({
    'feature': data_encoded.columns,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)

# Display top 15 most important features
print("Top 15 Most Important Features:")
print(feature_importance.head(15).to_string(index=False))

# Visualize feature importance
plt.figure(figsize=(10, 8))
top_features = feature_importance.head(15)
plt.barh(range(len(top_features)), top_features['importance'], color='steelblue')
plt.yticks(range(len(top_features)), top_features['feature'])
plt.xlabel('Importance')
plt.title('Top 15 Feature Importance for Predicting Video Views')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

# Example: Predict video views for a new channel
# You can modify these values to test predictions
example_features = {
    'subscribers': 50000000,  # 50 million subscribers
    'uploads': 1000,  # 1000 uploads
    'Country': 'United States',  # Country
    'category': 'Music'  # Category
}

# Create a DataFrame with the example features
example_df = pd.DataFrame([example_features])

# One-hot encode the example (need to match the training data columns)
example_encoded = pd.get_dummies(example_df)

# Align columns with training data (add missing columns with 0, remove extra columns)
example_encoded = example_encoded.reindex(columns=data_encoded.columns, fill_value=0)

# Scale the features
example_scaled = scaler.transform(example_encoded)

# Predict using Random Forest model
predicted_views = rf_model.predict(example_scaled)[0]

print(f"Example Channel Prediction:")
print(f"Subscribers: {example_features['subscribers']:,}")
print(f"Uploads: {example_features['uploads']}")
print(f"Country: {example_features['Country']}")
print(f"Category: {example_features['category']}")
print(f"\nPredicted Video Views: {predicted_views:,.2f} billion")
