import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
data = pd.read_csv('Global YouTube Statistics.csv', encoding='ISO-8859-1')

# Top 10 subscribers
top_10_youtubers = data.nlargest(10, 'subscribers')

plt.figure(figsize=(12, 6))
sns.barplot(x='subscribers', y='Youtuber', data=top_10_youtubers, hue='Youtuber', palette='Blues_d', legend=False)
plt.xlabel('Subscribers (in millions)', fontsize=12)
plt.ylabel('YouTube Channel', fontsize=12)
plt.title('Top 10 YouTube Channels by Subscribers', fontsize=16)
plt.show()

# Pie Chart: Distribution of Categories
category_counts = data['category'].value_counts()
plt.figure(figsize=(8, 8))
plt.pie(category_counts, labels=category_counts.index, autopct='%1.1f%%', startangle=140, colors=sns.color_palette("Set2"))
plt.title('Distribution of YouTube Channel Categories', fontsize=16)
plt.axis('equal')  # Equal aspect ratio ensures that pie is drawn as a circle
plt.show()

# Scatter Plot: Subscribers vs. Video Views
plt.figure(figsize=(10, 6))
sns.scatterplot(x='subscribers', y='video views', data=data, alpha=0.7, color='purple')
plt.xlabel('Subscribers (in millions)', fontsize=12)
plt.ylabel('Video Views (in billions)', fontsize=12)
plt.title('Subscribers vs. Video Views', fontsize=16)
plt.show()

# Histogram: Distribution of Video Uploads
plt.figure(figsize=(10, 6))
plt.hist(data['uploads'].dropna(), bins=30, color='teal', edgecolor='black', alpha=0.7)
plt.xlabel('Number of Uploads', fontsize=12)
plt.ylabel('Number of Channels', fontsize=12)
plt.title('Distribution of Video Uploads by Channels', fontsize=16)
plt.grid(True)
plt.show()

# Bar Plot: Channels by Country (Top 10 Countries by Number of Channels)
top_countries = data['Country'].value_counts().nlargest(10)

plt.figure(figsize=(10, 6))
sns.barplot(x=top_countries.values, y=top_countries.index, hue=top_countries.index, palette='coolwarm', legend=False)
plt.xlabel('Number of Channels', fontsize=12)
plt.ylabel('Country', fontsize=12)
plt.title('Top 10 Countries by Number of YouTube Channels', fontsize=16)
plt.show()

# Box Plot: Distribution of Subscribers by Category
plt.figure(figsize=(12, 6))
sns.boxplot(x='category', y='subscribers', data=data, hue='category', palette="Set3", legend=False)
plt.xticks(rotation=90)
plt.xlabel('Category', fontsize=12)
plt.ylabel('Subscribers (in millions)', fontsize=12)
plt.title('Distribution of Subscribers by Category', fontsize=16)
plt.show()

# Line Plot: Trend of Subscriber Growth Over Time for Top Channels
subscriber_trend = data.groupby('created_year')['subscribers'].sum()

plt.figure(figsize=(10, 6))
plt.plot(subscriber_trend.index, subscriber_trend.values, marker='o', linestyle='-', color='blue')
plt.xlabel('Year', fontsize=12)
plt.ylabel('Total Subscribers (in millions)', fontsize=12)
plt.title('Trend of Subscriber Growth Over Years', fontsize=16)
plt.grid(True)
plt.show()

# Heatmap: Correlation between Numerical Variables
numerical_data = data.select_dtypes(include=['float64', 'int64'])

corr_matrix = numerical_data.corr()

plt.figure(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', linewidths=0.5)
plt.title('Correlation Heatmap of Numerical Features', fontsize=16)
plt.show()
