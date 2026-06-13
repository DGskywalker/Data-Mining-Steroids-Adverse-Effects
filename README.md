# 🩺 Predictive Modeling of Steroid Adverse Effects

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3.0-F7931E.svg?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/pandas-2.0.0-150458.svg?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Matplotlib](https://img.shields.io/badge/matplotlib-3.7.0-013220.svg?logo=python&logoColor=white)](https://matplotlib.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An end-to-end data mining and machine learning pipeline to predict severe clinical outcomes in corticosteroid therapies. Using **147,933 patient cases** extracted from the **FDA Adverse Event Reporting System (FAERS)**, this project maps patient demographics, therapy duration, and drug interactions to clinical severity levels (Death, Hospitalization, Serious, and Non-Severe).

---

## 📋 Table of Contents
- [Project Overview](#-project-overview)
- [Dataset Architecture](#-dataset-architecture)
- [Pipeline Flow](#-pipeline-flow)
- [Feature Engineering](#-feature-engineering)
- [Model Performance & Comparison](#-model-performance--comparison)
- [Clinical Insights & Subgroup Analysis](#-clinical-insights--subgroup-analysis)
- [Model Diagnostics & Feature Importance](#-model-diagnostics--feature-importance)
- [Installation & Getting Started](#-installation--getting-started)
- [Author & Context](#-author--context)

---

## 🔍 Project Overview
Corticosteroids are highly effective anti-inflammatory agents, but they carry significant risks of severe adverse drug events (ADEs). This project aims to:
* **Ingest and preprocess** multi-table, raw quarterly FAERS datasets.
* **Identify steroid cases** using robust keyword-matching (covering 20+ common formulations).
* **Engineer predictive features** like treatment duration, reaction density, and interaction indicators.
* **Evaluate & compare** five classification algorithms (Decision Tree, KNN, Naive Bayes, Logistic Regression, and a Random Forest ensemble) to predict severe patient outcomes.

---

## 📊 Dataset Architecture
The raw data is derived from the **2025 Q1–Q4 FAERS databases**. The ingestion pipeline merges multiple entity tables into a single analytical record:

| Table | Total Raw Records | Role in Pipeline |
| :--- | :---: | :--- |
| **DEMO** | 1,617,444 | Demographics (Age, Sex, Country) |
| **DRUG** | 7,801,018 | Medication profile & Steroid validation |
| **REAC** | 5,657,830 | Adverse reaction terms (MedDRA encoded) |
| **OUTC** | 1,232,582 | Clinical outcomes (Death, Hospitalization, etc.) |
| **INDI** | 4,821,589 | Clinical indications |
| **THER** | 2,002,380 | Therapy start/end dates for duration |

> **Final Cleaned Dataset Size:** `147,933` unique patient cohorts.

---

## ⚙️ Pipeline Flow
```mermaid
graph TD
    A[Raw FAERS ZIP Archives] -->|1. Extraction & Parsing| B(preprocess.py)
    B -->|Filter 20+ Steroid Keywords| C[Merged Cohort Dataset]
    C -->|2. Feature Engineering & Scaling| D(data_mining.py)
    D -->|Stratified Train-Test Split 80/20| E[Modeling & Cross-Validation]
    E -->|Evaluate 5 Classifiers| F[Model Results & Metrics]
    F -->|3. Post-Processing & Plots| G(post_processing.py)
    G -->|Generate figures/ & reports/| H[Publication-ready Assets]
```

---

## 🛠️ Feature Engineering
A set of **11 predictive features** was curated and scaled for optimal machine learning performance:

| Feature | Type | Description |
| :--- | :---: | :--- |
| `age` | Numeric | Scaled age in years |
| `age_group` | Categorical | Child (0–17), Adult (18–64), Elderly (65+), Unknown |
| `sex` | Categorical | Patient gender (Male, Female, Unknown) |
| `reporter_country` | Categorical | Country where the event was reported |
| `primary_steroid` | Categorical | The primary corticosteroid formulation identified |
| `multiple_steroids` | Binary | True if the patient is on multiple concurrent steroid therapies |
| `reaction_count` | Numeric | Count of unique adverse reactions reported |
| `treatment_duration` | Numeric | Duration of steroid therapy in days |
| `reaction_density` | Numeric | Number of adverse reactions divided by treatment duration |
| `age_steroid_interaction` | Numeric | Interaction term between age and primary steroid type |

---

## 🏆 Model Performance & Comparison
Five classifiers were trained to predict whether a case results in a **Severe Outcome** (defined as Death or Hospitalization/Disability). The performance comparison shows the **Random Forest Ensemble** outperforming the other classifiers across key metrics.

### Performance Summary Table

| Classifier | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Ensemble)** | **0.7117** | **0.7257** | **0.5923** | **0.6523** | **0.7765** |
| **K-Nearest Neighbors (K-NN)** | 0.6885 | 0.6732 | 0.6172 | 0.6440 | 0.7406 |
| **Decision Tree** | 0.6712 | 0.6925 | 0.5029 | 0.5827 | 0.7260 |
| **Logistic Regression** | 0.6015 | 0.5948 | 0.3983 | 0.4771 | 0.6402 |
| **Naive Bayes** | 0.5909 | 0.6742 | 0.2008 | 0.3094 | 0.6337 |

### 📈 ROC Curves & Performance Metrics
<p align="center">
  <img src="reports/figures/figure_1_roc_curves.png" width="49%" alt="ROC Curves Comparison" />
  <img src="reports/figures/figure_2_model_comparison.png" width="49%" alt="Performance Metric Bar Chart" />
</p>

---

## 💡 Clinical Insights & Subgroup Analysis
Statistical and subgroup analyses revealed critical patterns in how steroid therapies translate to severe risk profiles.

### Key Insights
* **Elderly Vulnerability:** Patients aged 65+ exhibited a **51.7% severe outcome rate**, indicating a clear need for lower dosages or stricter monitoring in geriatric care.
* **Drug Formulation Safety:** Out of the primary steroids analyzed, **Fluticasone** demonstrated the safest profile with the lowest severe outcome rate (**33.3%**).
* **Poly-Steroid Therapy Risk:** Patients receiving multiple concurrent steroids had a significantly higher severe outcome rate (**55.3%**) than those on single-agent therapies.

### 📊 Subgroup Visualizations
<p align="center">
  <img src="reports/figures/figure_5_severity_by_steroid.png" width="49%" alt="Severity rate by Steroid type" />
  <img src="reports/figures/figure_6_age_severity.png" width="49%" alt="Severity rate by Age group" />
</p>

---

## 🎯 Model Diagnostics & Feature Importance
For clinical interpretability, we investigated the inner mechanics of the best-performing **Random Forest** classifier.

* **Top Predictor:** **Reaction Count** (the number of concurrently reported adverse symptoms) represents the strongest indicator of severity.
* **Demographics & Therapy Duration:** Age and overall treatment duration are key weights in predicting high-risk outcomes.

### 📊 Confusion Matrix & Feature Weights
<p align="center">
  <img src="reports/figures/figure_3_confusion_matrix.png" width="49%" alt="Confusion Matrix Heatmap" />
  <img src="reports/figures/figure_4_feature_importance.png" width="49%" alt="Feature Importance Weights" />
</p>

---

## 🚀 Installation & Getting Started

### 1. Prerequisites & Environment Setup
Clone this repository and verify you have Python 3.9+ installed:
```bash
# Clone the repository
git clone https://github.com/DGskywalker/Data-Mining-Steroids-Adverse-Effects.git
cd Data-Mining-Steroids-Adverse-Effects

# Set up virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Pipeline Ingestion & Execution
Run the pipeline steps in sequence to reproduce the dataset and modeling results:

```bash
# Step 1: Preprocess and extract FAERS data
python preprocess.py

# Step 2: Train machine learning models
python data_mining.py

# Step 3: Generate report visualizations and text summaries
python post_processing.py
```

---

## 👤 Author & Context
* **Author:** Divyansh Gupta
* **Institution:** BITS Pilani Dubai Campus
* **Academic Term:** Data Mining Project - II Semester 2025-26

### 📚 References
1. **FDA Adverse Event Reporting System (FAERS):** [Database access & FAQs](https://www.fda.gov/drugs/questions-and-answers-fdas-adverse-event-reporting-system-faers)
2. **Breiman, L. (2001):** Random Forests. *Machine Learning*, 45(1), 5-32.
3. **scikit-learn:** Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*.