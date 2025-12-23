import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Завантаження даних
df = pd.read_csv("heart_disease_uci.csv")

# Загальна інформація про дані
print(df.info())
print(df.describe())

# Перевірка пропущених значень
print("\nКількість пропусків у кожному стовпці:")
print(df.isnull().sum())

# Розподіли числових ознак
numeric_cols = ["age", "trestbps", "chol", "thalch", "oldpeak"]

for col in numeric_cols:
    plt.figure()
    sns.histplot(df[col], kde=True)
    plt.title(f"Розподіл ознаки {col}")
    plt.xlabel(col)
    plt.ylabel("Кількість спостережень")
    plt.show()

# Аналіз категоріальних змінних
categorical_cols = ["sex", "cp", "restecg", "exang", "slope", "thal"]

for col in categorical_cols:
    plt.figure()
    df[col].value_counts().plot(kind="bar")
    plt.title(f"Розподіл категорій: {col}")
    plt.xlabel(col)
    plt.ylabel("Кількість")
    plt.show()

# Виявлення аномалій за допомогою IQR
def detect_outliers_iqr(data, column):
    Q1 = data[column].quantile(0.25)
    Q3 = data[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    outliers = data[(data[column] < lower_bound) | (data[column] > upper_bound)]
    return outliers

for col in numeric_cols:
    outliers = detect_outliers_iqr(df, col)
    print(f"\nАномальні значення для ознаки {col}: {outliers.shape[0]} записів")

# Кореляційний аналіз
plt.figure(figsize=(10, 8))
sns.heatmap(df[numeric_cols + ["num"]].corr(), annot=True, cmap="coolwarm")
plt.title("Кореляційна матриця числових ознак")
plt.show()
