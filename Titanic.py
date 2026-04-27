# Import required libraries
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv("train.csv")

# Display first rows
df.head()
# Dataset shape
print("Dataset Shape:", df.shape)
# Column names
print("Feature Names:")
print(df.columns)
# Label column
print("Label Column:", "Survived")
# Data types
print("Data Types:")
print(df.dtypes)
df.info()

#identify data issues
print("Missing Values:")
print(df.isnull().sum())

print("Duplicate Rows:", df.duplicated().sum())
df.describe()  #Summary
 #Handle Missing Values
df['Age'].fillna(df['Age'].median(), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
df.drop(columns=['Cabin'], inplace=True)
print("Missing Values After Cleaning:")
print(df.isnull().sum())

#Encode Categorical Variables
le = LabelEncoder()

df['Sex'] = le.fit_transform(df['Sex'])

df[['Sex']].head()

df = pd.get_dummies(df, columns=['Embarked'])

df.head()
#Feature Scaling
#Normalization(Min-Max Scaling)
minmax = MinMaxScaler()

df[['Age','Fare']] = minmax.fit_transform(df[['Age','Fare']])

df[['Age','Fare']].head()
#Standardization (Z-score Scaling)
standard = StandardScaler()

df[['Age','Fare']] = standard.fit_transform(df[['Age','Fare']])

df[['Age','Fare']].head()

#dentify Features and Labels
y = df['Survived']
X = df.drop(columns=['Survived'])
print("Feature Shape:", X.shape)
print("Label Shape:", y.shape)
#final check
print("Final Processed Dataset:")
df.head()
