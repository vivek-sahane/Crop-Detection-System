import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report
import os

# Set style
sns.set_style("darkgrid")
plt.rcParams['figure.facecolor'] = '#1e1e1e'
plt.rcParams['axes.facecolor'] = '#2e2e2e'
plt.rcParams['text.color'] = '#ffffff'

# Create output directory
os.makedirs('static/plots', exist_ok=True)

# Load data
df = pd.read_csv('data/Crop_recommendation.csv')
X = df.drop('label', axis=1)
y = df['label']

# Preprocessing
le = LabelEncoder()
y_encoded = le.fit_transform(y)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_encoded, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 1. Feature Distributions
print("Generating feature distribution plots...")
fig, axes = plt.subplots(2, 4, figsize=(14, 8))
axes = axes.flatten()
features = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2']

for i, feature in enumerate(features):
    axes[i].hist(df[feature], bins=30, color=colors[i], alpha=0.7, edgecolor='white')
    axes[i].set_title(f'Distribution of {feature}', fontsize=11, fontweight='bold')
    axes[i].set_xlabel(feature)
    axes[i].set_ylabel('Frequency')

axes[-1].remove()
plt.tight_layout()
plt.savefig('static/plots/01_feature_distributions.png', dpi=100, bbox_inches='tight', facecolor='#1e1e1e')
print("[OK] Feature distributions saved")
plt.close()

# 2. Correlation Heatmap
print("Generating correlation heatmap...")
plt.figure(figsize=(10, 8))
corr_matrix = df.drop('label', axis=1).corr()
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0, 
            square=True, linewidths=1, cbar_kws={"shrink": 0.8},
            annot_kws={'color': 'white', 'fontsize': 9})
plt.title('Feature Correlation Heatmap', fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('static/plots/02_correlation_heatmap.png', dpi=100, bbox_inches='tight', facecolor='#1e1e1e')
print("[OK] Correlation heatmap saved")
plt.close()

# 3. Crop Distribution
print("Generating crop distribution chart...")
plt.figure(figsize=(12, 6))
crop_counts = df['label'].value_counts().sort_values(ascending=False)
bars = plt.bar(range(len(crop_counts)), crop_counts.values, color='#1f77b4', alpha=0.8, edgecolor='white')
plt.xlabel('Crop Type', fontsize=12, fontweight='bold')
plt.ylabel('Sample Count', fontsize=12, fontweight='bold')
plt.title('Distribution of Crop Samples', fontsize=14, fontweight='bold')
plt.xticks(range(len(crop_counts)), crop_counts.index, rotation=45, ha='right')
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('static/plots/03_crop_distribution.png', dpi=100, bbox_inches='tight', facecolor='#1e1e1e')
print("[OK] Crop distribution saved")
plt.close()

# 4. Feature Importance
print("Generating feature importance chart...")
feature_importance = model.feature_importances_
feature_names = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
sorted_idx = np.argsort(feature_importance)[::-1]

plt.figure(figsize=(10, 6))
bars = plt.barh(range(len(sorted_idx)), feature_importance[sorted_idx], color='#2ca02c', alpha=0.8, edgecolor='white')
plt.yticks(range(len(sorted_idx)), [feature_names[i] for i in sorted_idx])
plt.xlabel('Importance Score', fontsize=12, fontweight='bold')
plt.title('Feature Importance (Random Forest)', fontsize=14, fontweight='bold')
plt.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig('static/plots/04_feature_importance.png', dpi=100, bbox_inches='tight', facecolor='#1e1e1e')
print("[OK] Feature importance saved")
plt.close()

# 5. Confusion Matrix
print("Generating confusion matrix...")
y_pred = model.predict(X_test)
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(12, 10))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
            xticklabels=le.classes_[:len(cm)], yticklabels=le.classes_[:len(cm)],
            annot_kws={'fontsize': 8})
plt.xlabel('Predicted Crop', fontsize=12, fontweight='bold')
plt.ylabel('Actual Crop', fontsize=12, fontweight='bold')
plt.title('Confusion Matrix - Random Forest Model', fontsize=14, fontweight='bold', pad=20)
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig('static/plots/05_confusion_matrix.png', dpi=100, bbox_inches='tight', facecolor='#1e1e1e')
print("[OK] Confusion matrix saved")
plt.close()

# 6. Model Accuracy by Crop
print("Generating per-crop accuracy chart...")
crop_accuracies = []
crop_labels = []
for i, crop in enumerate(le.classes_):
    mask = y_test == i
    if mask.sum() > 0:
        accuracy = (y_pred[mask] == y_test[mask]).mean()
        crop_accuracies.append(accuracy * 100)
        crop_labels.append(crop)

sorted_idx = np.argsort(crop_accuracies)[::-1]
plt.figure(figsize=(12, 6))
colors_seq = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(crop_accuracies)))
bars = plt.bar(range(len(crop_accuracies)), [crop_accuracies[i] for i in sorted_idx], 
               color=[colors_seq[i] for i in sorted_idx], alpha=0.8, edgecolor='white')
plt.xlabel('Crop Type', fontsize=12, fontweight='bold')
plt.ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
plt.title('Model Accuracy by Crop', fontsize=14, fontweight='bold')
plt.xticks(range(len(crop_accuracies)), [crop_labels[i] for i in sorted_idx], rotation=45, ha='right')
plt.ylim(0, 105)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('static/plots/06_crop_accuracy.png', dpi=100, bbox_inches='tight', facecolor='#1e1e1e')
print("[OK] Per-crop accuracy saved")
plt.close()

# 7. Boxplot by Feature
print("Generating boxplot by feature...")
fig, axes = plt.subplots(2, 4, figsize=(14, 8))
axes = axes.flatten()
for i, feature in enumerate(features):
    df_plot = pd.DataFrame({feature: df[feature], 'Crop': df['label']})
    sns.boxplot(data=df_plot, y=feature, ax=axes[i], color='#ff7f0e')
    axes[i].set_title(f'{feature} Distribution', fontsize=11, fontweight='bold')
    axes[i].grid(axis='y', alpha=0.3)

axes[-1].remove()
plt.tight_layout()
plt.savefig('static/plots/07_feature_boxplots.png', dpi=100, bbox_inches='tight', facecolor='#1e1e1e')
print("[OK] Feature boxplots saved")
plt.close()

print("")
print("[SUCCESS] All visualizations generated successfully!")
print("Saved to: static/plots/")
