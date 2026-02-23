# Exploratory-Data-Analysis-EDA-

# ==================================================
# TITANIC DATASET - COMPLETE EDA IN ONE SCRIPT
# ==================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set(style="whitegrid")
pd.set_option("display.max_columns", None)

# -----------------------------
# 1. LOAD DATASET
# -----------------------------
df = pd.read_csv("tested.csv")

print("===== FIRST 5 ROWS =====")
print(df.head())

print("\n===== DATASET SHAPE =====")
print(df.shape)

print("\n===== DATASET INFO =====")
print(df.info())

print("\n===== STATISTICAL SUMMARY =====")
print(df.describe())

print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

print("\n===== VALUE COUNTS =====")
print("\nSurvival Count:\n", df['Survived'].value_counts())
print("\nGender Count:\n", df['Sex'].value_counts())
print("\nPassenger Class Count:\n", df['Pclass'].value_counts())

# -----------------------------
# 2. DATA CLEANING
# -----------------------------
df['Age'].fillna(df['Age'].median(), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)

if 'Cabin' in df.columns:
    df.drop(columns=['Cabin'], inplace=True)

print("\n===== MISSING VALUES AFTER CLEANING =====")
print(df.isnull().sum())

# -----------------------------
# 3. VISUALIZATIONS
# -----------------------------

# Survival Count
plt.figure(figsize=(6,4))
sns.countplot(x='Survived', data=df)
plt.title("Survival Count (0 = No, 1 = Yes)")
plt.show()

# Survival by Gender
plt.figure(figsize=(6,4))
sns.countplot(x='Sex', hue='Survived', data=df)
plt.title("Survival by Gender")
plt.show()

# Survival by Passenger Class
plt.figure(figsize=(6,4))
sns.countplot(x='Pclass', hue='Survived', data=df)
plt.title("Survival by Passenger Class")
plt.show()

# Age Distribution
plt.figure(figsize=(8,5))
sns.histplot(df['Age'], bins=30, kde=True)
plt.title("Age Distribution")
plt.show()

# Fare Distribution
plt.figure(figsize=(8,5))
sns.histplot(df['Fare'], bins=30, kde=True)
plt.title("Fare Distribution")
plt.show()

# Boxplot - Age vs Survival
plt.figure(figsize=(6,4))
sns.boxplot(x='Survived', y='Age', data=df)
plt.title("Age vs Survival")
plt.show()

# Boxplot - Fare vs Survival
plt.figure(figsize=(6,4))
sns.boxplot(x='Survived', y='Fare', data=df)
plt.title("Fare vs Survival")
plt.show()

# Correlation Heatmap
plt.figure(figsize=(10,6))
corr = df.corr(numeric_only=True)
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Correlation Heatmap")
plt.show()

# Pairplot
sns.pairplot(df[['Survived','Age','Fare','Pclass']], hue='Survived')
plt.show()

# -----------------------------
# 4. GROUP ANALYSIS
# -----------------------------
print("\n===== SURVIVAL RATE BY GENDER =====")
print(df.groupby('Sex')['Survived'].mean())

print("\n===== SURVIVAL RATE BY PASSENGER CLASS =====")
print(df.groupby('Pclass')['Survived'].mean())

print("\n===== SURVIVAL RATE BY EMBARKED PORT =====")
print(df.groupby('Embarked')['Survived'].mean())

print("\n===== AVERAGE FARE BY SURVIVAL =====")
print(df.groupby('Survived')['Fare'].mean())

print("\n===== AVERAGE AGE BY SURVIVAL =====")
print(df.groupby('Survived')['Age'].mean())

print("\n=========== FINAL SUMMARY INSIGHTS ===========")
print("1. Females have higher survival rate than males.")
print("2. First-class passengers have highest survival probability.")
print("3. Higher fare is positively related to survival.")
print("4. Age has moderate influence on survival.")
print("5. Passenger class strongly influences survival outcome.")
