"""
POST-PROCESSING PIPELINE
========================
Generate visualizations and final outputs for the report.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Set professional style for report figures
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("Set2")
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 11
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                            f1_score, roc_auc_score, confusion_matrix, 
                            classification_report, roc_curve, auc)

# ============================================================================
# SETUP
# ============================================================================

print("=" * 80)
print("POST-PROCESSING PIPELINE - GENERATING REPORT FIGURES")
print("=" * 80)

BASE_DIR = Path.cwd()
PROCESSED_DIR = BASE_DIR / "Data" / "Processed"
RESULTS_DIR = BASE_DIR / "results"
REPORTS_DIR = BASE_DIR / "reports" / "figures"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Load data
df = pd.read_csv(PROCESSED_DIR / "steroid_adverse_effects_preprocessed.csv")

# Recreate features (same as data_mining.py)
model_df = df.copy()

# Handle missing values
model_df['age'] = model_df['age'].fillna(model_df['age'].median())
model_df['treatment_duration'] = model_df['treatment_duration'].fillna(model_df['treatment_duration'].median())
model_df['sex'] = model_df['sex'].fillna('Unknown')
model_df['outcomes'] = model_df['outcomes'].fillna('No Outcome')
model_df['indications'] = model_df['indications'].fillna('Unknown')

# Create target
model_df['target_binary'] = model_df['severity_level'].apply(
    lambda x: 1 if x in ['Death', 'Severe (Hospitalization/Disability)'] else 0
)

# Encode categorical features
le_sex = LabelEncoder()
le_age_group = LabelEncoder()
le_steroid = LabelEncoder()
le_country = LabelEncoder()

model_df['sex_encoded'] = le_sex.fit_transform(model_df['sex'])
model_df['age_group_encoded'] = le_age_group.fit_transform(model_df['age_group'])
model_df['steroid_encoded'] = le_steroid.fit_transform(model_df['primary_steroid'])
model_df['country_encoded'] = le_country.fit_transform(model_df['reporter_country'])

# Additional features
model_df['age_steroid_interaction'] = model_df['age'] * model_df['steroid_encoded']
model_df['treatment_duration_safe'] = model_df['treatment_duration'].replace(0, 1)
model_df['reaction_density'] = model_df['reaction_count'] / model_df['treatment_duration_safe']
model_df['reaction_density'] = model_df['reaction_density'].clip(upper=model_df['reaction_density'].quantile(0.99))

# Select features
feature_columns = [
    'age', 'age_group_encoded', 'sex_encoded', 'country_encoded',
    'steroid_encoded', 'multiple_steroids', 'reaction_count',
    'treatment_duration', 'reaction_density', 'age_steroid_interaction'
]

X = model_df[feature_columns].copy()
y = model_df['target_binary'].copy()

# Scale features
scaler = StandardScaler()
numerical_cols = ['age', 'reaction_count', 'treatment_duration', 'reaction_density', 'age_steroid_interaction']
X[numerical_cols] = scaler.fit_transform(X[numerical_cols])

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Define models
models = {
    'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=10),
    'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5),
    'Naive Bayes': GaussianNB(),
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest (Novel)': RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1)
}

# Train all models and collect predictions
print("\n📊 Training models for visualization...")
predictions = {}
probabilities = {}

for name, model in models.items():
    print(f"   Training {name}...")
    model.fit(X_train, y_train)
    predictions[name] = model.predict(X_test)
    if hasattr(model, 'predict_proba'):
        probabilities[name] = model.predict_proba(X_test)[:, 1]

print("   ✓ All models trained!")

# ============================================================================
# FIGURE 1: ROC Curves Comparison
# ============================================================================

print("\n📊 Generating Figure 1: ROC Curves Comparison...")

fig1, ax1 = plt.subplots(figsize=(10, 8))

for name, probs in probabilities.items():
    fpr, tpr, _ = roc_curve(y_test, probs)
    roc_auc = auc(fpr, tpr)
    ax1.plot(fpr, tpr, linewidth=2, label=f'{name} (AUC = {roc_auc:.3f})')

ax1.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
ax1.set_xlabel('False Positive Rate', fontsize=12)
ax1.set_ylabel('True Positive Rate', fontsize=12)
ax1.set_title('Figure 1: ROC Curves for Steroid Adverse Effect Severity Prediction', fontsize=14, fontweight='bold')
ax1.legend(loc='lower right', fontsize=10)
ax1.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(REPORTS_DIR / 'figure_1_roc_curves.png', dpi=300, bbox_inches='tight')
plt.close()
print("   ✓ Saved: reports/figures/figure_1_roc_curves.png")

# ============================================================================
# FIGURE 2: Model Performance Comparison Bar Chart
# ============================================================================

print("\n📊 Generating Figure 2: Model Performance Comparison...")

# Load results from CSV
results_df = pd.read_csv(RESULTS_DIR / "model_comparison_results.csv", index_col=0)

fig2, ax2 = plt.subplots(figsize=(12, 6))

metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
x = np.arange(len(results_df.index))
width = 0.15
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

for i, (metric, color) in enumerate(zip(metrics, colors)):
    values = results_df[metric].values
    bars = ax2.bar(x + i * width, values, width, label=metric, color=color, alpha=0.8)
    
    # Add value labels on bars
    for bar, val in zip(bars, values):
        if val != 'N/A' and not pd.isna(val):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=8, rotation=0)

ax2.set_xlabel('Model', fontsize=12)
ax2.set_ylabel('Score', fontsize=12)
ax2.set_title('Figure 2: Performance Comparison of Classification Models', fontsize=14, fontweight='bold')
ax2.set_xticks(x + width * 2)
ax2.set_xticklabels(results_df.index, rotation=15, ha='right')
ax2.legend(loc='lower right', fontsize=10)
ax2.set_ylim(0, 1.0)
ax2.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(REPORTS_DIR / 'figure_2_model_comparison.png', dpi=300, bbox_inches='tight')
plt.close()
print("   ✓ Saved: reports/figures/figure_2_model_comparison.png")

# ============================================================================
# FIGURE 3: Confusion Matrix Heatmap (Best Model)
# ============================================================================

print("\n📊 Generating Figure 3: Confusion Matrix Heatmap...")

best_model = models['Random Forest (Novel)']
y_pred_best = best_model.predict(X_test)
cm = confusion_matrix(y_test, y_pred_best)

fig3, ax3 = plt.subplots(figsize=(8, 6))

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax3,
            xticklabels=['Non-Severe', 'Severe'],
            yticklabels=['Non-Severe', 'Severe'],
            annot_kws={'size': 14, 'fontweight': 'bold'})

ax3.set_xlabel('Predicted Label', fontsize=12)
ax3.set_ylabel('True Label', fontsize=12)
ax3.set_title('Figure 3: Confusion Matrix - Random Forest (Novel Method)', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig(REPORTS_DIR / 'figure_3_confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.close()
print("   ✓ Saved: reports/figures/figure_3_confusion_matrix.png")

# ============================================================================
# FIGURE 4: Feature Importance (Random Forest)
# ============================================================================

print("\n📊 Generating Figure 4: Feature Importance...")

rf_model = models['Random Forest (Novel)']
importances = rf_model.feature_importances_
indices = np.argsort(importances)[::-1]

feature_names = [
    'Age', 'Age Group', 'Sex', 'Country', 
    'Steroid Type', 'Multiple Steroids', 'Reaction Count',
    'Treatment Duration', 'Reaction Density', 'Age-Steroid Interaction'
]

fig4, ax4 = plt.subplots(figsize=(10, 6))

bars = ax4.barh(range(len(indices)), importances[indices], color='steelblue')
ax4.set_yticks(range(len(indices)))
ax4.set_yticklabels([feature_names[i] for i in indices])
ax4.set_xlabel('Feature Importance', fontsize=12)
ax4.set_title('Figure 4: Feature Importance - Random Forest Model', fontsize=14, fontweight='bold')
ax4.invert_yaxis()
ax4.grid(True, alpha=0.3, axis='x')

# Add value labels
for i, (bar, imp) in enumerate(zip(bars, importances[indices])):
    ax4.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height()/2,
            f'{imp:.3f}', va='center', fontsize=10)

plt.tight_layout()
plt.savefig(REPORTS_DIR / 'figure_4_feature_importance.png', dpi=300, bbox_inches='tight')
plt.close()
print("   ✓ Saved: reports/figures/figure_4_feature_importance.png")

# ============================================================================
# FIGURE 5: Severity Distribution by Steroid Type
# ============================================================================

print("\n📊 Generating Figure 5: Severity by Steroid Type...")

fig5, ax5 = plt.subplots(figsize=(12, 6))

# Use model_df which has target_binary
top_steroids = model_df['primary_steroid'].value_counts().head(6).index
plot_data = model_df[model_df['primary_steroid'].isin(top_steroids)]

# Calculate severe rate for each steroid
severe_rates = {}
for steroid in top_steroids:
    steroid_df = plot_data[plot_data['primary_steroid'] == steroid]
    severe_rates[steroid] = steroid_df['target_binary'].mean() * 100

steroids = list(severe_rates.keys())
rates = list(severe_rates.values())
colors = plt.cm.RdYlGn_r([r/100 for r in rates])

bars = ax5.bar(steroids, rates, color=colors, edgecolor='black')
ax5.axhline(y=model_df['target_binary'].mean()*100, color='blue', linestyle='--', 
           label=f'Overall Average: {model_df["target_binary"].mean()*100:.1f}%')

# Add value labels
for bar, rate in zip(bars, rates):
    ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
            f'{rate:.1f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')

ax5.set_xlabel('Steroid Type', fontsize=12)
ax5.set_ylabel('Severe Outcome Rate (%)', fontsize=12)
ax5.set_title('Figure 5: Severe Outcome Rate by Steroid Type', fontsize=14, fontweight='bold')
ax5.legend(loc='upper right', fontsize=10)
ax5.set_xticklabels(steroids, rotation=15, ha='right')
ax5.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(REPORTS_DIR / 'figure_5_severity_by_steroid.png', dpi=300, bbox_inches='tight')
plt.close()
print("   ✓ Saved: reports/figures/figure_5_severity_by_steroid.png")

# ============================================================================
# FIGURE 6: Age Group vs Severity
# ============================================================================

print("\n📊 Generating Figure 6: Age Group vs Severity...")

fig6, ax6 = plt.subplots(figsize=(8, 6))

# Use model_df which has target_binary
age_severe = model_df.groupby('age_group')['target_binary'].mean() * 100
age_severe = age_severe.sort_values(ascending=False)

colors = ['#ff9999' if x == 'Elderly (65+)' else '#66b3ff' if x == 'Adult (18-64)' 
          else '#99ff99' if x == 'Child (0-17)' else '#ffcc99' for x in age_severe.index]

bars = ax6.bar(age_severe.index, age_severe.values, color=colors, edgecolor='black')
ax6.axhline(y=model_df['target_binary'].mean()*100, color='red', linestyle='--', 
           label=f'Overall Average: {model_df["target_binary"].mean()*100:.1f}%')

for bar, rate in zip(bars, age_severe.values):
    ax6.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
            f'{rate:.1f}%', ha='center', va='bottom', fontsize=12, fontweight='bold')

ax6.set_xlabel('Age Group', fontsize=12)
ax6.set_ylabel('Severe Outcome Rate (%)', fontsize=12)
ax6.set_title('Figure 6: Severe Outcome Rate by Age Group', fontsize=14, fontweight='bold')
ax6.legend(loc='upper right', fontsize=10)
ax6.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(REPORTS_DIR / 'figure_6_age_severity.png', dpi=300, bbox_inches='tight')
plt.close()
print("   ✓ Saved: reports/figures/figure_6_age_severity.png")

# ============================================================================
# FINAL SUMMARY REPORT
# ============================================================================

print("\n📊 Generating Final Summary Report...")

with open(REPORTS_DIR.parent / "final_summary_report.txt", "w") as f:
    f.write("=" * 80 + "\n")
    f.write("FINAL SUMMARY REPORT - STEROID ADVERSE EFFECTS DATA MINING\n")
    f.write("=" * 80 + "\n\n")
    
    f.write("DATASET OVERVIEW:\n")
    f.write("-" * 40 + "\n")
    f.write(f"Total cases: {len(model_df):,}\n")
    f.write(f"Severe cases: {model_df['target_binary'].sum():,} ({model_df['target_binary'].mean()*100:.1f}%)\n")
    f.write(f"Features used: {len(feature_columns)}\n\n")
    
    f.write("MODEL PERFORMANCE COMPARISON:\n")
    f.write("-" * 40 + "\n")
    f.write(results_df.to_string())
    f.write("\n\n")
    
    f.write("BEST MODEL: Random Forest (Novel)\n")
    f.write("-" * 40 + "\n")
    f.write(f"Accuracy:  {results_df.loc['Random Forest (Novel)', 'Accuracy']:.4f}\n")
    f.write(f"Precision: {results_df.loc['Random Forest (Novel)', 'Precision']:.4f}\n")
    f.write(f"Recall:    {results_df.loc['Random Forest (Novel)', 'Recall']:.4f}\n")
    f.write(f"F1-Score:  {results_df.loc['Random Forest (Novel)', 'F1-Score']:.4f}\n")
    f.write(f"ROC-AUC:   {results_df.loc['Random Forest (Novel)', 'ROC-AUC']:.4f}\n\n")
    
    f.write("CONFUSION MATRIX (Random Forest):\n")
    f.write("-" * 40 + "\n")
    cm = confusion_matrix(y_test, y_pred_best)
    f.write(f"True Negatives:  {cm[0,0]:,}\n")
    f.write(f"False Positives: {cm[0,1]:,}\n")
    f.write(f"False Negatives: {cm[1,0]:,}\n")
    f.write(f"True Positives:  {cm[1,1]:,}\n\n")
    
    f.write("TOP FEATURES (by importance):\n")
    f.write("-" * 40 + "\n")
    for i in range(5):
        idx = indices[i]
        f.write(f"{i+1}. {feature_names[idx]}: {importances[idx]:.4f}\n")
    
    f.write("\n" + "=" * 80 + "\n")
    f.write("Report generated for BITS Pilani Dubai Campus - Data Mining Project\n")
    f.write("II Semester 2025-26\n")
    f.write("=" * 80 + "\n")

print("   ✓ Saved: reports/final_summary_report.txt")

# ============================================================================
# COMPLETE
# ============================================================================

print("\n" + "=" * 80)
print("POST-PROCESSING COMPLETE")
print("=" * 80)

print(f"""
📊 Generated Files:
   reports/figures/
      ✓ figure_1_roc_curves.png
      ✓ figure_2_model_comparison.png
      ✓ figure_3_confusion_matrix.png
      ✓ figure_4_feature_importance.png
      ✓ figure_5_severity_by_steroid.png
      ✓ figure_6_age_severity.png
   reports/
      ✓ final_summary_report.txt

📋 Ready for final report compilation!
""")

print("=" * 80)
