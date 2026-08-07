# ==========================================
# AUTOMOBILE DATASET ANALYSIS
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# (a) Read the Dataset
# ==========================================

df = pd.read_csv("Automobile_data.csv")

print("First 5 Records")
print(df.head())

print("\nDataset Shape")
print(df.shape)

print("\nColumn Names")
print(df.columns)

print("\nData Types")
print(df.dtypes)

print("\nMissing Values")
print(df.isnull().sum())

print("\nStatistical Summary")
print(df.describe())

# ==========================================
# Data Cleaning
# ==========================================

# Replace '?' with NaN
df.replace('?', np.nan, inplace=True)

# Convert numeric columns
numeric_cols = [
    'normalized-losses', 'bore', 'stroke',
    'horsepower', 'peak-rpm', 'price'
]

for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# ==========================================
# Exploratory Data Analysis (EDA)
# ==========================================

# Fuel Type Count
sns.countplot(x='fuel-type', data=df)
plt.title("Fuel Type Distribution")
plt.show()

# Body Style Count
sns.countplot(x='body-style', data=df)
plt.title("Body Style Distribution")
plt.show()

# Drive Wheels
sns.countplot(x='drive-wheels', data=df)
plt.title("Drive Wheels")
plt.show()

# Horsepower Distribution
plt.figure(figsize=(6,4))
sns.histplot(df['horsepower'].dropna(), bins=20, kde=True)
plt.title("Horsepower Distribution")
plt.show()

# Price Distribution
plt.figure(figsize=(6,4))
sns.histplot(df['price'].dropna(), bins=20, kde=True)
plt.title("Price Distribution")
plt.show()

# Correlation Heatmap
plt.figure(figsize=(10,8))
sns.heatmap(df.corr(numeric_only=True),
            annot=True,
            cmap='coolwarm')

plt.title("Correlation Matrix")
plt.show()

# ==========================================
# (b) Identify Attributes
# ==========================================

print("\nNumeric Attributes")
numeric = df.select_dtypes(include=['int64','float64']).columns
print(numeric)

print("\nNominal Attributes")
nominal = [
    'make',
    'fuel-type',
    'body-style',
    'drive-wheels',
    'engine-type'
]
print(nominal)

print("\nBinary Attributes")
binary = ['fuel-type']
print(binary)

# ==========================================
# (c) Nominal Attribute Dissimilarity
# Example:
# fuel-type vs body-style
# Simple Matching Dissimilarity
# ==========================================

fuel = df['fuel-type']
body = df['body-style']

count = 0
total = 0

for f, b in zip(fuel, body):

    if pd.isna(f) or pd.isna(b):
        continue

    total += 1

    if f != b:
        count += 1

dissimilarity = count / total

print("\nNominal Attribute Dissimilarity")
print("Fuel-type vs Body-style =", dissimilarity)

# ==========================================
# (d) Numeric Attribute Dissimilarity
# Example:
# Horsepower and Price
# Euclidean Distance
# ==========================================

temp = df[['horsepower','price']].dropna()

hp1 = temp.iloc[0]['horsepower']
price1 = temp.iloc[0]['price']

hp2 = temp.iloc[1]['horsepower']
price2 = temp.iloc[1]['price']

distance = np.sqrt((hp1-hp2)**2 + (price1-price2)**2)

print("\nEuclidean Distance")
print(distance)

# ==========================================
# Manhattan Distance
# ==========================================

manhattan = abs(hp1-hp2) + abs(price1-price2)

print("\nManhattan Distance")
print(manhattan)

# ==========================================
# Minkowski Distance (p=3)
# ==========================================

minkowski = (
    (abs(hp1-hp2)**3) +
    (abs(price1-price2)**3)
) ** (1/3)

print("\nMinkowski Distance")
print(minkowski)

# ==========================================
# Cosine Dissimilarity
# ==========================================

A = np.array([hp1, price1])
B = np.array([hp2, price2])

cosine_similarity = np.dot(A,B) / (
    np.linalg.norm(A) * np.linalg.norm(B)
)

cosine_dissimilarity = 1 - cosine_similarity

print("\nCosine Dissimilarity")
print(cosine_dissimilarity)