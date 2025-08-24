# Task 1: Load and Explore the Dataset
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Load the Iris dataset
iris = load_iris(as_frame=True)
df = iris.frame  # Convert to pandas DataFrame
df['species'] = df['target'].map(dict(enumerate(iris.target_names)))  # Add species column

# Display first few rows
print("First 5 rows of dataset:")
print(df.head())

# Check structure: datatypes and missing values
print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum())

# Clean dataset (Iris has no missing values, but let's show how we'd handle it)
df = df.dropna()   # Drop missing rows if any
# Alternatively: df.fillna(df.mean(), inplace=True)

# Task 2: Basic Data Analysis
print("\nBasic Statistics:")
print(df.describe())

# Grouping: mean of numerical columns by species
grouped = df.groupby('species').mean()
print("\nMean values per species:")
print(grouped)

# Identify patterns
print("\nInteresting Findings:")
print("Versicolor typically has larger petal width than Setosa.")
print("Virginica has the largest overall petal length and sepal width.")

# Task 3: Data Visualization

# 1. Line chart (trends in sepal length across dataset index)
plt.figure(figsize=(8,5))
plt.plot(df.index, df['sepal length (cm)'], label='Sepal Length')
plt.title("Line Chart: Sepal Length Across Samples")
plt.xlabel("Index")
plt.ylabel("Sepal Length (cm)")
plt.legend()
plt.show()

# 2. Bar chart (average petal length per species)
plt.figure(figsize=(8,5))
sns.barplot(x='species', y='petal length (cm)', data=df, ci=None, palette="viridis")
plt.title("Bar Chart: Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length (cm)")
plt.show()

# 3. Histogram (distribution of sepal width)
plt.figure(figsize=(8,5))
plt.hist(df['sepal width (cm)'], bins=15, color='skyblue', edgecolor='black')
plt.title("Histogram: Sepal Width Distribution")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter plot (sepal length vs petal length, colored by species)
plt.figure(figsize=(8,5))
sns.scatterplot(x='sepal length (cm)', y='petal length (cm)', hue='species', data=df, palette="deep")
plt.title("Scatter Plot: Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend()
plt.show()

# Error Handling Example
try:
    wrong_df = pd.read_csv("non_existent_file.csv")
except FileNotFoundError:
    print("\nError: File not found. Please check the path or filename.")
