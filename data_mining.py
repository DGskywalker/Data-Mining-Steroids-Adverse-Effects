"""
DATA MINING PIPELINE
====================
Steroid Adverse Effects Severity Prediction
Author: BITS Pilani Dubai Campus
Date: 2026
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Set visualization style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("Set2")

# sklearn imports - ALL IN ONE PLACE
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                            f1_score, roc_auc_score, confusion_matrix, 
                            classification_report)

# ============================================================================
# STEP 1: LOAD PREPROCESSED DATA
# ============================================================================

print("=" * 80)
print("DATA MINING PIPELINE - STEROID ADVERSE EFFECTS")
print("=" * 80)

BASE_DIR = Path.cwd()
PROCESSED_DIR = BASE_DIR / "Data" / "Processed"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# Load data
data_path = PROCESSED_DIR / "steroid_adverse_effects_preprocessed.csv"
df = pd.read_csv(data_path)

print(f"\n📊 Dataset Loaded:")
print(f"   Total cases: {len(df):,}")
print(f"   Total features: {len(df.columns)}")
print(f"   Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

# ============================================================================
# STEP 2: EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================================

print("\n" + "=" * 80)
print("STEP 2: Exploratory Data Analysis")
print("=" * 80)

# ----------------------------------------------------------------------------
# 2.1: Data Overview
# ----------------------------------------------------------------------------
print("\n📊 Data Overview:")
print(f"\nColumns and Data Types:")
print(df.dtypes)

print(f"\nMissing Values:")
missing = df.isnull().sum()
missing_pct = (missing / len(df)) * 100
missing_df = pd.DataFrame({'Missing': missing, 'Percent': missing_pct})
missing_df = missing_df[missing_df['Missing'] > 0].sort_values('Percent', ascending=False)
if len(missing_df) > 0:
    print(missing_df)
else:
    print("   No missing values!")

# ----------------------------------------------------------------------------
# 2.2: Target Variable Analysis
# ----------------------------------------------------------------------------
print("\n" + "-" * 40)
print("Target Variable: Severity Level")
print("-" * 40)

severity_counts = df['severity_level'].value_counts()
print(f"\nSeverity Level Distribution:")
for level, count in severity_counts.items():
    pct = count / len(df) * 100
    print(f"   {level}: {count:,} ({pct:.1f}%)")

# Create binary target for classification (Severe vs Non-Severe)
# Severe = Death + Severe (Hospitalization/Disability)
df['target_binary'] = df['severity_level'].apply(
    lambda x: 1 if x in ['Death', 'Severe (Hospitalization/Disability)'] else 0
)

print(f"\n📊 Binary Target (Severe vs Non-Severe):")
binary_counts = df['target_binary'].value_counts()
print(f"   Severe (1): {binary_counts[1]:,} ({binary_counts[1]/len(df)*100:.1f}%)")
print(f"   Non-Severe (0): {binary_counts[0]:,} ({binary_counts[0]/len(df)*100:.1f}%)")

# ----------------------------------------------------------------------------
# 2.3: Feature Distributions
# ----------------------------------------------------------------------------
print("\n" + "-" * 40)
print("Feature Distributions")
print("-" * 40)

# Age group distribution
print(f"\n📊 Age Group:")
for group, count in df['age_group'].value_counts().items():
    print(f"   {group}: {count:,} ({count/len(df)*100:.1f}%)")

# Sex distribution
print(f"\n📊 Sex:")
for sex, count in df['sex'].value_counts().items():
    print(f"   {sex}: {count:,} ({count/len(df)*100:.1f}%)")

# Steroid types (top 5)
print(f"\n📊 Top 5 Primary Steroids:")
for steroid, count in df['primary_steroid'].value_counts().head(5).items():
    print(f"   {steroid}: {count:,} ({count/len(df)*100:.1f}%)")

# Multiple steroids
print(f"\n📊 Multiple Steroids:")
multi_counts = df['multiple_steroids'].value_counts()
print(f"   Single steroid: {multi_counts[False]:,} ({multi_counts[False]/len(df)*100:.1f}%)")
print(f"   Multiple steroids: {multi_counts[True]:,} ({multi_counts[True]/len(df)*100:.1f}%)")

# Reaction count statistics
print(f"\n📊 Reaction Count:")
print(f"   Mean: {df['reaction_count'].mean():.1f}")
print(f"   Median: {df['reaction_count'].median():.0f}")
print(f"   Min: {df['reaction_count'].min()}")
print(f"   Max: {df['reaction_count'].max()}")

# ----------------------------------------------------------------------------
# 2.4: Correlation with Target
# ----------------------------------------------------------------------------
print("\n" + "-" * 40)
print("Feature-Target Relationships")
print("-" * 40)

# Severity by age group
print(f"\n📊 Severe Outcome Rate by Age Group:")
for group in df['age_group'].unique():
    group_df = df[df['age_group'] == group]
    severe_rate = group_df['target_binary'].mean() * 100
    print(f"   {group}: {severe_rate:.1f}% severe")

# Severity by sex
print(f"\n📊 Severe Outcome Rate by Sex:")
for sex in df['sex'].dropna().unique():
    sex_df = df[df['sex'] == sex]
    severe_rate = sex_df['target_binary'].mean() * 100
    print(f"   {sex}: {severe_rate:.1f}% severe")

# Severity by multiple steroids
print(f"\n📊 Severe Outcome Rate by Steroid Count:")
single_df = df[df['multiple_steroids'] == False]
multi_df = df[df['multiple_steroids'] == True]
print(f"   Single steroid: {single_df['target_binary'].mean()*100:.1f}% severe")
print(f"   Multiple steroids: {multi_df['target_binary'].mean()*100:.1f}% severe")

# Severity by top steroids
print(f"\n📊 Severe Outcome Rate by Top Steroids:")
for steroid in df['primary_steroid'].value_counts().head(5).index:
    steroid_df = df[df['primary_steroid'] == steroid]
    severe_rate = steroid_df['target_binary'].mean() * 100
    print(f"   {steroid}: {severe_rate:.1f}% severe")

print("\n" + "=" * 80)
print("STEP 2 COMPLETE - EDA Finished")
print("=" * 80)

# ============================================================================
# STEP 3: FEATURE ENGINEERING FOR MODELING
# ============================================================================

print("\n" + "=" * 80)
print("STEP 3: Feature Engineering for Modeling")
print("=" * 80)

# Create a copy for modeling
model_df = df.copy()

# ----------------------------------------------------------------------------
# 3.1: Handle Missing Values
# ----------------------------------------------------------------------------
print("\n📊 Handling Missing Values:")

# Fill numerical features with median
model_df['age'] = model_df['age'].fillna(model_df['age'].median())
model_df['treatment_duration'] = model_df['treatment_duration'].fillna(model_df['treatment_duration'].median())

# Fill categorical features with mode or 'Unknown'
model_df['sex'] = model_df['sex'].fillna('Unknown')
model_df['outcomes'] = model_df['outcomes'].fillna('No Outcome')
model_df['indications'] = model_df['indications'].fillna('Unknown')

print(f"   ✓ Filled numerical missing values with median")
print(f"   ✓ Filled categorical missing values with 'Unknown'")

# ----------------------------------------------------------------------------
# 3.2: Encode Categorical Features
# ----------------------------------------------------------------------------
print("\n📊 Encoding Categorical Features:")

# Label encode categorical variables
le_sex = LabelEncoder()
le_age_group = LabelEncoder()
le_steroid = LabelEncoder()
le_country = LabelEncoder()

model_df['sex_encoded'] = le_sex.fit_transform(model_df['sex'])
model_df['age_group_encoded'] = le_age_group.fit_transform(model_df['age_group'])
model_df['steroid_encoded'] = le_steroid.fit_transform(model_df['primary_steroid'])
model_df['country_encoded'] = le_country.fit_transform(model_df['reporter_country'])

print(f"   ✓ Sex: {len(le_sex.classes_)} categories")
print(f"   ✓ Age Group: {len(le_age_group.classes_)} categories")
print(f"   ✓ Steroid Type: {len(le_steroid.classes_)} categories")
print(f"   ✓ Country: {len(le_country.classes_)} categories")

# ----------------------------------------------------------------------------
# 3.3: Create Additional Features
# ----------------------------------------------------------------------------
print("\n📊 Creating Additional Features:")

# Age-steroid interaction (simple)
model_df['age_steroid_interaction'] = model_df['age'] * model_df['steroid_encoded']

# Reaction density (reactions per day of treatment - capped)
model_df['treatment_duration_safe'] = model_df['treatment_duration'].replace(0, 1)
model_df['reaction_density'] = model_df['reaction_count'] / model_df['treatment_duration_safe']
model_df['reaction_density'] = model_df['reaction_density'].clip(upper=model_df['reaction_density'].quantile(0.99))

print(f"   ✓ Age-Steroid interaction")
print(f"   ✓ Reaction density (reactions/day)")

# ----------------------------------------------------------------------------
# 3.4: Select Features for Modeling
# ----------------------------------------------------------------------------
print("\n📊 Feature Selection:")

feature_columns = [
    'age',
    'age_group_encoded',
    'sex_encoded',
    'country_encoded',
    'steroid_encoded',
    'multiple_steroids',
    'reaction_count',
    'treatment_duration',
    'reaction_density',
    'age_steroid_interaction'
]

X = model_df[feature_columns].copy()
y = model_df['target_binary'].copy()  # Binary target: 1=Severe, 0=Non-Severe

print(f"   Selected {len(feature_columns)} features:")
for i, col in enumerate(feature_columns, 1):
    print(f"      {i:2d}. {col}")

print(f"\n   Target: target_binary (Severe=1, Non-Severe=0)")
print(f"   Feature matrix shape: {X.shape}")
print(f"   Target vector shape: {y.shape}")

# ----------------------------------------------------------------------------
# 3.5: Scale Numerical Features
# ----------------------------------------------------------------------------
print("\n📊 Scaling Numerical Features:")

scaler = StandardScaler()
numerical_cols = ['age', 'reaction_count', 'treatment_duration', 'reaction_density', 'age_steroid_interaction']
X[numerical_cols] = scaler.fit_transform(X[numerical_cols])

print(f"   ✓ Scaled: {numerical_cols}")

# ----------------------------------------------------------------------------
# 3.6: Save Feature Matrix
# ----------------------------------------------------------------------------
print("\n📊 Saving Feature Matrix:")

# Save X and y for modeling
X.to_csv(RESULTS_DIR / "X_features.csv", index=False)
y.to_csv(RESULTS_DIR / "y_target.csv", index=False)

print(f"   ✓ X saved to: results/X_features.csv")
print(f"   ✓ y saved to: results/y_target.csv")

print("\n" + "=" * 80)
print("STEP 3 COMPLETE - Features Ready for Modeling")
print("=" * 80)

# ============================================================================
# STEP 4: MODEL TRAINING AND EVALUATION
# ============================================================================

print("\n" + "=" * 80)
print("STEP 4: Model Training and Evaluation")
print("=" * 80)

# ----------------------------------------------------------------------------
# 4.1: Train-Test Split
# ----------------------------------------------------------------------------
print("\n📊 Train-Test Split:")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"   Training set: {len(X_train):,} samples")
print(f"   Test set: {len(X_test):,} samples")
print(f"   Train severe rate: {y_train.mean()*100:.1f}%")
print(f"   Test severe rate: {y_test.mean()*100:.1f}%")

# ----------------------------------------------------------------------------
# 4.2: Define Models (4 Baseline + 1 Novel)
# ----------------------------------------------------------------------------
print("\n📊 Defining Models:")

models = {
    'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=10),
    'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5),
    'Naive Bayes': GaussianNB(),
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest (Novel)': RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1)
}

print("   Models to evaluate:")
for i, name in enumerate(models.keys(), 1):
    print(f"      {i}. {name}")

# ----------------------------------------------------------------------------
# 4.3: Train and Evaluate Each Model
# ----------------------------------------------------------------------------
print("\n📊 Training and Evaluating Models:")
print("-" * 80)

results = {}

for name, model in models.items():
    print(f"\n🔧 {name}:")
    
    # Train model
    model.fit(X_train, y_train)
    
    # Predictions
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
    
    # Calculate metrics
    metrics = {
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1-Score': f1_score(y_test, y_pred),
        'ROC-AUC': roc_auc_score(y_test, y_proba) if y_proba is not None else 'N/A'
    }
    
    results[name] = metrics
    
    # Print results
    print(f"      Accuracy:  {metrics['Accuracy']:.4f}")
    print(f"      Precision: {metrics['Precision']:.4f}")
    print(f"      Recall:    {metrics['Recall']:.4f}")
    print(f"      F1-Score:  {metrics['F1-Score']:.4f}")
    if metrics['ROC-AUC'] != 'N/A':
        print(f"      ROC-AUC:   {metrics['ROC-AUC']:.4f}")
    
    # Cross-validation score
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='f1')
    print(f"      CV F1 (5-fold): {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

# ----------------------------------------------------------------------------
# 4.4: Results Summary Table
# ----------------------------------------------------------------------------
print("\n" + "=" * 80)
print("RESULTS SUMMARY")
print("=" * 80)

results_df = pd.DataFrame(results).T
results_df = results_df.round(4)

print("\n📊 Performance Metrics Comparison:")
print(results_df.to_string())

# Find best model for each metric
print("\n🏆 Best Model by Metric:")
for metric in ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']:
    if metric in results_df.columns and results_df[metric].dtype != 'object':
        best_model = results_df[metric].idxmax()
        best_value = results_df[metric].max()
        print(f"   {metric}: {best_model} ({best_value:.4f})")

# ----------------------------------------------------------------------------
# 4.5: Save Results
# ----------------------------------------------------------------------------
print("\n📊 Saving Results:")

# Save results table
results_df.to_csv(RESULTS_DIR / "model_comparison_results.csv")
print(f"   ✓ Results saved to: results/model_comparison_results.csv")

# Save detailed classification report for best model
best_model_name = results_df['F1-Score'].idxmax()
best_model = models[best_model_name]
y_pred_best = best_model.predict(X_test)

report = classification_report(y_test, y_pred_best, target_names=['Non-Severe', 'Severe'])
with open(RESULTS_DIR / "classification_report.txt", "w") as f:
    f.write(f"Best Model: {best_model_name}\n")
    f.write("=" * 50 + "\n")
    f.write(report)

print(f"   ✓ Classification report saved to: results/classification_report.txt")

# ----------------------------------------------------------------------------
# 4.6: Confusion Matrix for Best Model
# ----------------------------------------------------------------------------
print("\n📊 Confusion Matrix for Best Model:")
cm = confusion_matrix(y_test, y_pred_best)
print(f"\n   {best_model_name}:")
print(f"      True Negatives:  {cm[0,0]:,}")
print(f"      False Positives: {cm[0,1]:,}")
print(f"      False Negatives: {cm[1,0]:,}")
print(f"      True Positives:  {cm[1,1]:,}")

print("\n" + "=" * 80)
print("STEP 4 COMPLETE - Modeling Finished")
print("=" * 80)