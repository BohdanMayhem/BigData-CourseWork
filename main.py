from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, 
                           precision_score, recall_score, f1_score, roc_auc_score, roc_curve)
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
import os

# Налаштування відображення графіків
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10
sns.set_style("whitegrid")

# Завантаження даних
df = pd.read_csv("heart_disease_uci.csv")

# Формування цільової змінної (бінарна класифікація)
df["target"] = df["num"].apply(lambda x: 1 if x > 0 else 0)

# Аналіз розподілу класів
print("="*60)
print("АНАЛІЗ РОЗПОДІЛУ КЛАСІВ")
print("="*60)
print(f"Кількість записів: {len(df)}")
print(f"Здорові (target=0): {len(df[df['target']==0])} ({len(df[df['target']==0])/len(df)*100:.1f}%)")
print(f"Хворі на серце (target=1): {len(df[df['target']==1])} ({len(df[df['target']==1])/len(df)*100:.1f}%)")

# Заповнення пропущених значень в числових стовпцях
numeric_cols = ['age', 'trestbps', 'chol', 'thalch', 'oldpeak']
for col in numeric_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        df[col] = df[col].fillna(df[col].median())

# Заповнення пропущених значень в категоріальних стовпцях
categorical_cols = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal']
for col in categorical_cols:
    if col in df.columns:
        df[col] = df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else 'missing')

# Виділення ознак та цільової змінної
X = df.drop(columns=["num", "target", "id", "dataset"])  # Видаляємо ID та dataset як неінформативні
y = df["target"]

# Визначення типів стовпців
numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
categorical_features = X.select_dtypes(include=['object']).columns.tolist()

print("\n" + "="*60)
print("ОПИС ОЗНАК")
print("="*60)
print("Числові ознаки:", numeric_features)
print("Категоріальні ознаки:", categorical_features)

# Створення препроцесора
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

# Розділення на тренувальну та тестову вибірки
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\n" + "="*60)
print("РОЗПОДІЛ ДАНИХ")
print("="*60)
print("Розмір тренувальної вибірки:", X_train.shape)
print("Розмір тестової вибірки:", X_test.shape)
print(f"\nРозподіл класів у тренувальній вибірці:")
print(y_train.value_counts())
print(f"\nРозподіл класів у тестовій вибірці:")
print(y_test.value_counts())

# Створення словника для зберігання результатів
results = {}

# 1. Логістична регресія
print("\n" + "="*60)
print("ЛОГІСТИЧНА РЕГРЕСІЯ")
print("="*60)

log_reg_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(max_iter=1000, random_state=42))
])

log_reg_pipeline.fit(X_train, y_train)
y_pred_lr = log_reg_pipeline.predict(X_test)
y_pred_proba_lr = log_reg_pipeline.predict_proba(X_test)[:, 1]

# Обчислення метрик
accuracy_lr = accuracy_score(y_test, y_pred_lr)
precision_lr = precision_score(y_test, y_pred_lr)
recall_lr = recall_score(y_test, y_pred_lr)
f1_lr = f1_score(y_test, y_pred_lr)
roc_auc_lr = roc_auc_score(y_test, y_pred_proba_lr)
conf_matrix_lr = confusion_matrix(y_test, y_pred_lr)

results["Logistic Regression"] = {
    "y_pred": y_pred_lr,
    "y_pred_proba": y_pred_proba_lr,
    "accuracy": accuracy_lr,
    "precision": precision_lr,
    "recall": recall_lr,
    "f1": f1_lr,
    "f1_score": f1_lr,  # Дублюємо для уникнення помилки
    "roc_auc": roc_auc_lr,
    "conf_matrix": conf_matrix_lr
}

print(f"Accuracy: {accuracy_lr:.4f}")
print(f"Precision: {precision_lr:.4f}")
print(f"Recall: {recall_lr:.4f}")
print(f"F1-Score: {f1_lr:.4f}")
print(f"AUC-ROC: {roc_auc_lr:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred_lr))
print("\nConfusion Matrix:")
print(conf_matrix_lr)

# Аналіз False Negatives для Logistic Regression
print("\nАНАЛІЗ FALSE NEGATIVES (Логістична регресія):")
tn, fp, fn, tp = conf_matrix_lr.ravel()
print(f"False Negatives: {fn} (пацієнти з хворобою серця, яких модель помилково класифікувала як здорових)")
print(f"Це становить {fn/(fn+tp)*100:.1f}% від всіх фактично хворих пацієнтів")

# 2. SVM
print("\n" + "="*60)
print("МАШИНИ ОПОРНИХ ВЕКТОРІВ (SVM)")
print("="*60)

svm_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', SVC(kernel="rbf", random_state=42, probability=True))
])

svm_pipeline.fit(X_train, y_train)
y_pred_svm = svm_pipeline.predict(X_test)
y_pred_proba_svm = svm_pipeline.predict_proba(X_test)[:, 1]

# Обчислення метрик
accuracy_svm = accuracy_score(y_test, y_pred_svm)
precision_svm = precision_score(y_test, y_pred_svm)
recall_svm = recall_score(y_test, y_pred_svm)
f1_svm = f1_score(y_test, y_pred_svm)
roc_auc_svm = roc_auc_score(y_test, y_pred_proba_svm)
conf_matrix_svm = confusion_matrix(y_test, y_pred_svm)

results["SVM"] = {
    "y_pred": y_pred_svm,
    "y_pred_proba": y_pred_proba_svm,
    "accuracy": accuracy_svm,
    "precision": precision_svm,
    "recall": recall_svm,
    "f1": f1_svm,
    "f1_score": f1_svm,  # Дублюємо для уникнення помилки
    "roc_auc": roc_auc_svm,
    "conf_matrix": conf_matrix_svm
}

print(f"Accuracy: {accuracy_svm:.4f}")
print(f"Precision: {precision_svm:.4f}")
print(f"Recall: {recall_svm:.4f}")
print(f"F1-Score: {f1_svm:.4f}")
print(f"AUC-ROC: {roc_auc_svm:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred_svm))

# 3. kNN
print("\n" + "="*60)
print("k-НАЙБЛИЖЧИХ СУСІДІВ (kNN)")
print("="*60)

knn_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', KNeighborsClassifier(n_neighbors=5))
])

knn_pipeline.fit(X_train, y_train)
y_pred_knn = knn_pipeline.predict(X_test)
y_pred_proba_knn = knn_pipeline.predict_proba(X_test)[:, 1]

# Обчислення метрик
accuracy_knn = accuracy_score(y_test, y_pred_knn)
precision_knn = precision_score(y_test, y_pred_knn)
recall_knn = recall_score(y_test, y_pred_knn)
f1_knn = f1_score(y_test, y_pred_knn)
roc_auc_knn = roc_auc_score(y_test, y_pred_proba_knn)
conf_matrix_knn = confusion_matrix(y_test, y_pred_knn)

results["kNN"] = {
    "y_pred": y_pred_knn,
    "y_pred_proba": y_pred_proba_knn,
    "accuracy": accuracy_knn,
    "precision": precision_knn,
    "recall": recall_knn,
    "f1": f1_knn,
    "f1_score": f1_knn,  # Дублюємо для уникнення помилки
    "roc_auc": roc_auc_knn,
    "conf_matrix": conf_matrix_knn
}

print(f"Accuracy: {accuracy_knn:.4f}")
print(f"Precision: {precision_knn:.4f}")
print(f"Recall: {recall_knn:.4f}")
print(f"F1-Score: {f1_knn:.4f}")
print(f"AUC-ROC: {roc_auc_knn:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred_knn))

# 4. Дерево рішень
print("\n" + "="*60)
print("ДЕРЕВО РІШЕНЬ")
print("="*60)

dt_pipeline = Pipeline(steps=[
    ('preprocessor', ColumnTransformer(
        transformers=[
            ('num', SimpleImputer(strategy='median'), numeric_features),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features)
        ])),
    ('classifier', DecisionTreeClassifier(random_state=42, max_depth=5))
])

dt_pipeline.fit(X_train, y_train)
y_pred_dt = dt_pipeline.predict(X_test)
y_pred_proba_dt = dt_pipeline.predict_proba(X_test)[:, 1]

# Обчислення метрик
accuracy_dt = accuracy_score(y_test, y_pred_dt)
precision_dt = precision_score(y_test, y_pred_dt)
recall_dt = recall_score(y_test, y_pred_dt)
f1_dt = f1_score(y_test, y_pred_dt)
roc_auc_dt = roc_auc_score(y_test, y_pred_proba_dt)
conf_matrix_dt = confusion_matrix(y_test, y_pred_dt)

results["Decision Tree"] = {
    "y_pred": y_pred_dt,
    "y_pred_proba": y_pred_proba_dt,
    "accuracy": accuracy_dt,
    "precision": precision_dt,
    "recall": recall_dt,
    "f1": f1_dt,
    "f1_score": f1_dt,  # Дублюємо для уникнення помилки
    "roc_auc": roc_auc_dt,
    "conf_matrix": conf_matrix_dt
}

print(f"Accuracy: {accuracy_dt:.4f}")
print(f"Precision: {precision_dt:.4f}")
print(f"Recall: {recall_dt:.4f}")
print(f"F1-Score: {f1_dt:.4f}")
print(f"AUC-ROC: {roc_auc_dt:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred_dt))

# ============================================================================
# ВІЗУАЛІЗАЦІЯ РЕЗУЛЬТАТІВ
# ============================================================================

# 1. Порівняльна таблиця метрик
print("\n" + "="*80)
print("ПОРІВНЯЛЬНА ТАБЛИЦЯ МЕТРИК УСІХ МОДЕЛЕЙ")
print("="*80)

metrics_df = pd.DataFrame({
    "Model": list(results.keys()),
    "Accuracy": [results[model]["accuracy"] for model in results],
    "Precision": [results[model]["precision"] for model in results],
    "Recall": [results[model]["recall"] for model in results],
    "F1-Score": [results[model]["f1"] for model in results],
    "AUC-ROC": [results[model]["roc_auc"] for model in results]
})

print(metrics_df.round(4).to_string(index=False))

# 2. Матриці плутанини (виправлена версія)
print("\n" + "="*80)
print("МАТРИЦІ ПЛУТАНИНИ (CONFUSION MATRICES)")
print("="*80)

fig, axes = plt.subplots(2, 2, figsize=(14, 12))
axes = axes.ravel()

for idx, (model_name, model_results) in enumerate(results.items()):
    cm = model_results["conf_matrix"]
    ax = axes[idx]
    
    # Створюємо heatmap
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Здорові (0)', 'Хворі (1)'],
                yticklabels=['Здорові (0)', 'Хворі (1)'],
                annot_kws={"size": 12})
    
    ax.set_title(f'{model_name}', fontsize=14, fontweight='bold', pad=20)
    ax.set_xlabel('Прогнозований клас', fontsize=12, labelpad=10)
    ax.set_ylabel('Фактичний клас', fontsize=12, labelpad=10)
    
    # Додавання анотацій для False Negatives (покращене розташування)
    tn, fp, fn, tp = cm.ravel()
    
    # Додаємо анотацію під графіком
    ax.text(0.5, -0.2, f'False Negatives: {fn} ({fn/(fn+tp)*100:.1f}% від хворих)',
            transform=ax.transAxes, ha='center', fontsize=10,
            bbox=dict(boxstyle='round,pad=0.3', facecolor='lightcoral', alpha=0.5))

plt.tight_layout()
plt.subplots_adjust(hspace=0.4, wspace=0.3)  # Додаємо більше простору

os.makedirs("img", exist_ok=True)
plt.savefig('img/confusion_matrices.png', dpi=300, bbox_inches='tight')
plt.show()

# 3. ROC-криві
print("\n" + "="*80)
print("ROC-КРИВІ")
print("="*80)

plt.figure(figsize=(10, 8))

for model_name, model_results in results.items():
    fpr, tpr, _ = roc_curve(y_test, model_results["y_pred_proba"])
    plt.plot(fpr, tpr, label=f'{model_name} (AUC = {model_results["roc_auc"]:.3f})', linewidth=2)

plt.plot([0, 1], [0, 1], 'k--', label='Випадковий класифікатор (AUC = 0.5)')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate (Recall)', fontsize=12)
plt.title('ROC-криві для всіх моделей', fontsize=14, fontweight='bold')
plt.legend(loc='lower right', fontsize=10)
plt.grid(True, alpha=0.3)
plt.savefig('img/roc_curves.png', dpi=300, bbox_inches='tight')
plt.show()

# 4. Порівняльна діаграма метрик (виправлена версія)
print("\n" + "="*80)
print("ПОРІВНЯЛЬНА ДІАГРАМА ОСНОВНИХ МЕТРИК")
print("="*80)

# Створюємо словник для зіставлення назв метрик з ключами в results
metric_mapping = {
    'Accuracy': 'accuracy',
    'Precision': 'precision',
    'Recall': 'recall',
    'F1-Score': 'f1'  # Використовуємо 'f1' замість 'f1_score'
}

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.ravel()

colors = ['#4CAF50', '#2196F3', '#FF9800', '#F44336']
model_names = list(results.keys())

for idx, (metric_display, metric_key) in enumerate(metric_mapping.items()):
    ax = axes[idx]
    values = [results[model][metric_key] for model in model_names]
    bars = ax.bar(model_names, values, color=colors[idx])
    ax.set_title(f'{metric_display}', fontsize=12, fontweight='bold')
    ax.set_ylim([0, 1])
    ax.set_ylabel('Значення', fontsize=10)
    ax.grid(axis='y', alpha=0.3)
    
    # Обертання назв моделей для кращого читання
    ax.set_xticklabels(model_names, rotation=15, ha='right', fontsize=10)
    
    # Додавання значень на стовпці
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{height:.3f}', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig('img/metrics_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

# 5. Комбінована діаграма всіх метрик
print("\n" + "="*80)
print("КОМБІНОВАНА ДІАГРАМА ВСІХ МЕТРИК")
print("="*80)

plt.figure(figsize=(12, 8))

x = np.arange(len(model_names))
width = 0.2

metrics_to_plot = ['accuracy', 'precision', 'recall', 'f1']
metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
colors_combined = ['#4CAF50', '#2196F3', '#FF9800', '#F44336']

for i, (metric, label) in enumerate(zip(metrics_to_plot, metric_labels)):
    values = [results[model][metric] for model in model_names]
    plt.bar(x + i*width - 1.5*width, values, width, label=label, color=colors_combined[i])

plt.xlabel('Моделі', fontsize=12)
plt.ylabel('Значення метрик', fontsize=12)
plt.title('Порівняння всіх метрик по моделях', fontsize=14, fontweight='bold')
plt.xticks(x, model_names, rotation=15, ha='right')
plt.ylim(0, 1)
plt.legend(loc='upper left', bbox_to_anchor=(1, 1))
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('img/all_metrics_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

# 6. Аналіз False Negatives по всіх моделях
print("\n" + "="*80)
print("ДЕТАЛЬНИЙ АНАЛІЗ FALSE NEGATIVES ПО ВСІХ МОДЕЛЯХ")
print("="*80)

fn_analysis = pd.DataFrame({
    "Model": list(results.keys()),
    "False Negatives": [results[model]["conf_matrix"].ravel()[2] for model in results],
    "True Positives": [results[model]["conf_matrix"].ravel()[3] for model in results],
    "Total Actual Positives": [results[model]["conf_matrix"].ravel()[2] + results[model]["conf_matrix"].ravel()[3] for model in results],
    "Recall": [results[model]["recall"] for model in results]
})

fn_analysis["FN Rate (%)"] = (fn_analysis["False Negatives"] / fn_analysis["Total Actual Positives"] * 100).round(1)
print(fn_analysis.to_string(index=False))

# Візуалізація False Negatives
plt.figure(figsize=(10, 6))
bars = plt.bar(fn_analysis["Model"], fn_analysis["FN Rate (%)"], color='lightcoral')
plt.xlabel('Моделі', fontsize=12)
plt.ylabel('False Negatives Rate (%)', fontsize=12)
plt.title('Відсоток False Negatives по моделях', fontsize=14, fontweight='bold')
plt.ylim(0, 100)

# Додавання значень на стовпці
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height + 1,
            f'{height:.1f}%', ha='center', va='bottom', fontsize=10)

plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('img/false_negatives_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# ============================================================================
# АНАЛІЗ ТА ВИСНОВКИ
# ============================================================================

print("\n" + "="*100)
print("АНАЛІЗ РЕЗУЛЬТАТІВ ТА ВИСНОВКИ")
print("="*100)

print("\n1. ЗНАЧЕННЯ METRIC RECALL У МЕДИЧНИХ ЗАДАЧАХ:")
print("-" * 50)
print("У задачах діагностики захворювань, особливо серцево-судинних, метрика Recall (повнота) є КРИТИЧНО ВАЖЛИВОЮ.")
print("\nПричина: False Negatives (хибно-негативні результати) мають серйозніші наслідки, ніж False Positives.")
print("\nНАСЛІДКИ FALSE NEGATIVES:")
print("  • Пацієнт з хворобою серця отримує негативний діагноз")
print("  • Не отримує необхідного лікування")
print("  • Ризик серцевого нападу, інфаркту або навіть смерті")
print("  • Можливість ускладнень через несвоєчасне лікування")
print("\nНАСЛІДКИ FALSE POSITIVES:")
print("  • Здоровий пацієнт отримує позитивний діагноз")
print("  • Зайві обстеження та стрес")
print("  • Зайві витрати на додаткові аналізи")
print("  • Але: пацієнт отримує додаткове обстеження, що зазвичай безпечно")

print("\n2. ПОРІВНЯННЯ МОДЕЛЕЙ ЗА РЕЗУЛЬТАТАМИ:")
print("-" * 50)

# Знаходження найкращої моделі за кожною метрикою
best_accuracy = metrics_df.loc[metrics_df['Accuracy'].idxmax()]
best_recall = metrics_df.loc[metrics_df['Recall'].idxmax()]
best_f1 = metrics_df.loc[metrics_df['F1-Score'].idxmax()]
best_auc = metrics_df.loc[metrics_df['AUC-ROC'].idxmax()]

print(f"Найкраща точність (Accuracy): {best_accuracy['Model']} ({best_accuracy['Accuracy']:.4f})")
print(f"Найкраща повнота (Recall): {best_recall['Model']} ({best_recall['Recall']:.4f})")
print(f"Найкращий F1-Score: {best_f1['Model']} ({best_f1['F1-Score']:.4f})")
print(f"Найкращий AUC-ROC: {best_auc['Model']} ({best_auc['AUC-ROC']:.4f})")

print("\n3. РЕКОМЕНДАЦІЇ ДЛЯ ВИБОРУ МОДЕЛІ:")
print("-" * 50)
print("Для медичної діагностики рекомендується вибирати модель з ВИСОКИМ RECALL,")
print("навіть якщо це призводить до трохи нижчої загальної точності.")
print("\nОБҐРУНТУВАННЯ:")
print("- Безпека пацієнта є пріоритетом")
print("- Краще помилитися в бік зайвого обстеження, ніж пропустити захворювання")
print("- False Negatives мають більш серйозні наслідки, ніж False Positives")

print("\n4. ВИСНОВОК:")
print("-" * 50)
print("На основі аналізу, для даної задачі діагностики хвороб серця рекомендується:")
print(f"✓ {best_recall['Model']} як основна модель (найвищий Recall = {best_recall['Recall']:.4f})")
print("✓ Підвищення порогу класифікації для зменшення False Negatives")
print("✓ Регулярна перевірка та калібрування моделі на нових даних")
print("✓ Комбінування з іншими методами діагностики для підвищення надійності")

# Збереження результатів у файл
summary_df = pd.DataFrame({
    'Model': list(results.keys()),
    'Accuracy': [f"{results[m]['accuracy']:.4f}" for m in results],
    'Precision': [f"{results[m]['precision']:.4f}" for m in results],
    'Recall': [f"{results[m]['recall']:.4f}" for m in results],
    'F1-Score': [f"{results[m]['f1']:.4f}" for m in results],
    'AUC-ROC': [f"{results[m]['roc_auc']:.4f}" for m in results],
    'False_Negatives': [results[m]['conf_matrix'].ravel()[2] for m in results],
    'False_Positives': [results[m]['conf_matrix'].ravel()[1] for m in results],
    'FN_Rate_%': [f"{(results[m]['conf_matrix'].ravel()[2]/(results[m]['conf_matrix'].ravel()[2]+results[m]['conf_matrix'].ravel()[3])*100):.1f}" 
                  for m in results]
})

print("\n" + "="*80)
print("ЗВЕДЕНА ТАБЛИЦЯ РЕЗУЛЬТАТІВ")
print("="*80)
print(summary_df.to_string(index=False))

# Збереження результатів у CSV
summary_df.to_csv('model_comparison_results.csv', index=False, encoding='utf-8-sig')
print("\nРезультати збережено у файл 'model_comparison_results.csv'")

# Збереження детальних результатів
detailed_results = pd.DataFrame({
    'Model': [model for model in results for _ in range(4)],
    'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score'] * len(results),
    'Value': [value for model in results for value in [
        results[model]['accuracy'],
        results[model]['precision'],
        results[model]['recall'],
        results[model]['f1']
    ]]
})

detailed_results.to_csv('detailed_metrics_results.csv', index=False, encoding='utf-8-sig')
print("Детальні результати збережено у файл 'detailed_metrics_results.csv'")

# Збереження найкращої моделі
# Задаємо ваги
weights = {
    'Accuracy': 0.15,
    'Precision': 0.15,
    'Recall': 0.40,     # головна метрика
    'F1-Score': 0.20,
    'AUC-ROC': 0.10
}

# Рахуємо інтегральний score
metrics_df['Overall_Score'] = (
    metrics_df['Accuracy'] * weights['Accuracy'] +
    metrics_df['Precision'] * weights['Precision'] +
    metrics_df['Recall'] * weights['Recall'] +
    metrics_df['F1-Score'] * weights['F1-Score'] +
    metrics_df['AUC-ROC'] * weights['AUC-ROC']
)

# Обираємо найкращу модель
best_row = metrics_df.loc[metrics_df['Overall_Score'].idxmax()]
best_model_name = best_row['Model']

print("Найкраща модель за сукупністю метрик:", best_model_name)
print(best_row)

pipelines = {
    "Logistic Regression": log_reg_pipeline,
    "SVM": svm_pipeline,
    "kNN": knn_pipeline,
    "Decision Tree": dt_pipeline
}

best_pipeline = pipelines[best_model_name]

import joblib

joblib.dump(best_pipeline, 'best_heart_disease_model.pkl')
print("Модель збережено у файл best_heart_disease_model.pkl")

