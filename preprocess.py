"""
FAERS Steroid Data Preprocessing Pipeline
=========================================
Step-by-step preprocessing for steroid adverse effects analysis.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# SETUP
# ============================================================================

BASE_DIR = Path.cwd()
RAW_DIR = BASE_DIR / "Data" / "Raw" / "ASCII"
PROCESSED_DIR = BASE_DIR / "Data" / "Processed"
PROCESSED_DIR.mkdir(exist_ok=True)

# Tables to process (excluding RPSR which is less relevant)
TABLES = ['DEMO', 'DRUG', 'REAC', 'OUTC', 'INDI', 'THER']
QUARTERS = ['Q1', 'Q2', 'Q3', 'Q4']
YEAR = '25'

print("=" * 80)
print("FAERS STEROID DATA PREPROCESSING PIPELINE")
print("=" * 80)

# ============================================================================
# STEP 1: LOAD AND COMBINE QUARTERLY FILES
# ============================================================================

print("\n" + "=" * 80)
print("STEP 1: Loading 2025 Quarterly Data")
print("=" * 80)

combined_data = {}

for table in TABLES:
    print(f"\n📂 Loading {table} files...")
    dfs = []
    
    for q in QUARTERS:
        file_path = RAW_DIR / f"{table}{YEAR}{q}.txt"
        if file_path.exists():
            df = pd.read_csv(file_path, delimiter='$', encoding='latin1', 
                           low_memory=False, on_bad_lines='skip')
            df.columns = df.columns.str.strip()
            dfs.append(df)
            print(f"   ✓ {table}{YEAR}{q}.txt: {len(df):,} rows")
        else:
            print(f"   ✗ {table}{YEAR}{q}.txt: not found")
    
    if dfs:
        combined_data[table] = pd.concat(dfs, ignore_index=True)
        print(f"   📊 Combined {table}: {len(combined_data[table]):,} total rows, {len(combined_data[table].columns)} columns")
    else:
        combined_data[table] = pd.DataFrame()
        print(f"   ⚠ No data for {table}")

print("\n" + "=" * 80)
print("STEP 1 COMPLETE")
print("=" * 80)
# ============================================================================
# STEP 2: DATA EXPLORATION AND COLUMN SELECTION
# ============================================================================

print("\n" + "=" * 80)
print("STEP 2: Column Selection (Keeping Relevant Attributes)")
print("=" * 80)

# Define relevant columns for each table (based on steroid adverse effects project)
relevant_columns = {
    'DEMO': ['primaryid', 'caseid', 'age', 'age_cod', 'sex', 'reporter_country'],
    'DRUG': ['primaryid', 'caseid', 'drug_seq', 'role_cod', 'drugname', 'route', 'dose_amt', 'dose_unit'],
    'REAC': ['primaryid', 'caseid', 'pt'],  # pt = preferred term (adverse reaction)
    'OUTC': ['primaryid', 'caseid', 'outc_cod'],
    'INDI': ['primaryid', 'caseid', 'indi_pt'],
    'THER': ['primaryid', 'caseid', 'start_dt', 'end_dt', 'dur', 'dur_cod']
}

cleaned_data = {}

for table in TABLES:
    df = combined_data[table].copy()
    original_rows = len(df)
    original_cols = len(df.columns)
    
    # Keep only relevant columns that exist in the dataframe
    keep_cols = [col for col in relevant_columns[table] if col in df.columns]
    df = df[keep_cols]
    
    cleaned_data[table] = df
    
    print(f"\n📊 {table}:")
    print(f"   Rows: {original_rows:,}")
    print(f"   Columns: {original_cols} → {len(keep_cols)}")
    print(f"   Kept: {keep_cols}")
    
    # Show sample of cleaned data
    print(f"\n   Sample (first 3 rows):")
    print(df.head(3).to_string(index=False))

print("\n" + "=" * 80)
print("STEP 2 COMPLETE")
print("=" * 80)
# ============================================================================
# STEP 3: REMOVE DUPLICATES
# ============================================================================

print("\n" + "=" * 80)
print("STEP 3: Removing Duplicates")
print("=" * 80)

for table in TABLES:
    df = cleaned_data[table]
    original_rows = len(df)
    
    # Remove duplicate rows
    df = df.drop_duplicates()
    new_rows = len(df)
    removed = original_rows - new_rows
    
    cleaned_data[table] = df
    
    print(f"\n📊 {table}:")
    print(f"   Original rows: {original_rows:,}")
    print(f"   Duplicates removed: {removed:,} ({removed/original_rows*100:.2f}%)")
    print(f"   Remaining rows: {new_rows:,}")

print("\n" + "=" * 80)
print("STEP 3 COMPLETE")
print("=" * 80)
# ============================================================================
# STEP 4: FILTER FOR STEROID-RELATED CASES
# ============================================================================

print("\n" + "=" * 80)
print("STEP 4: Filtering for Steroid-Related Cases")
print("=" * 80)

# Define steroid keywords
steroid_keywords = [
    'PREDNISONE', 'PREDNISOLONE', 'METHYLPREDNISOLONE',
    'DEXAMETHASONE', 'HYDROCORTISONE', 'CORTISONE',
    'BETAMETHASONE', 'TRIAMCINOLONE', 'FLUTICASONE',
    'BUDESONIDE', 'BECLOMETHASONE', 'FLUDROCORTISONE',
    'CORTICOSTEROID', 'STEROID', 'MEDROL', 'SOLUMEDROL',
    'DEPO-MEDROL', 'METHYLPRED', 'PRED', 'CORTISOL'
]

print(f"\n🔍 Searching for {len(steroid_keywords)} steroid keywords...")

# Filter DRUG table for steroids
drug_df = cleaned_data['DRUG'].copy()
drug_df['drugname_upper'] = drug_df['drugname'].astype(str).str.upper()
drug_df['is_steroid'] = drug_df['drugname_upper'].apply(
    lambda x: any(kw in x for kw in steroid_keywords)
)

steroid_drugs = drug_df[drug_df['is_steroid'] == True]
steroid_case_ids = set(steroid_drugs['primaryid'].unique())

print(f"\n📊 DRUG table:")
print(f"   Total drug records: {len(drug_df):,}")
print(f"   Steroid-related records: {len(steroid_drugs):,} ({len(steroid_drugs)/len(drug_df)*100:.2f}%)")
print(f"   Unique steroid cases: {len(steroid_case_ids):,}")

# Remove the helper column
steroid_drugs = steroid_drugs.drop(columns=['drugname_upper', 'is_steroid'])
cleaned_data['DRUG'] = steroid_drugs

# Filter all other tables to keep only steroid cases
print("\n📊 Filtering other tables to steroid cases only:")

for table in ['DEMO', 'REAC', 'OUTC', 'INDI', 'THER']:
    df = cleaned_data[table]
    original_rows = len(df)
    
    df_filtered = df[df['primaryid'].isin(steroid_case_ids)]
    cleaned_data[table] = df_filtered
    
    remaining = len(df_filtered)
    removed = original_rows - remaining
    
    print(f"   {table}: {original_rows:,} → {remaining:,} rows ({removed:,} removed, {remaining/original_rows*100:.2f}% kept)")

print("\n" + "=" * 80)
print("STEP 4 COMPLETE")
print("=" * 80)
# ============================================================================
# STEP 5: HANDLE MISSING VALUES AND DATA CLEANING
# ============================================================================

print("\n" + "=" * 80)
print("STEP 5: Handling Missing Values and Data Cleaning")
print("=" * 80)

for table in TABLES:
    df = cleaned_data[table].copy()
    
    print(f"\n📊 {table}:")
    print(f"   Rows: {len(df):,}")
    
    # Calculate missing percentages
    missing = df.isnull().sum()
    missing_pct = (missing / len(df)) * 100
    missing_df = pd.DataFrame({
        'Column': missing.index,
        'Missing': missing.values,
        'Percent': missing_pct.values
    })
    missing_df = missing_df[missing_df['Missing'] > 0].sort_values('Percent', ascending=False)
    
    if len(missing_df) > 0:
        print(f"   Missing values (top 5):")
        for _, row in missing_df.head(5).iterrows():
            print(f"      {row['Column']}: {row['Missing']:,} ({row['Percent']:.1f}%)")
        
        # Drop columns with >70% missing
        high_missing_cols = missing_df[missing_df['Percent'] > 70]['Column'].tolist()
        if high_missing_cols:
            df = df.drop(columns=high_missing_cols)
            print(f"   Dropped (>70% missing): {high_missing_cols}")
    else:
        print(f"   No missing values")
    
    # Clean specific columns
    if table == 'DEMO':
        # Clean age: remove unrealistic values
        if 'age' in df.columns:
            df['age'] = pd.to_numeric(df['age'], errors='coerce')
            df.loc[df['age'] > 120, 'age'] = np.nan
            df.loc[df['age'] < 0, 'age'] = np.nan
            print(f"   Cleaned 'age' column (removed >120 and <0)")
    
    if table == 'DRUG':
        # Clean dose_amt
        if 'dose_amt' in df.columns:
            df['dose_amt'] = pd.to_numeric(df['dose_amt'], errors='coerce')
            df.loc[df['dose_amt'] < 0, 'dose_amt'] = np.nan
    
    cleaned_data[table] = df

print("\n" + "=" * 80)
print("STEP 5 COMPLETE")
print("=" * 80)
# ============================================================================
# STEP 6: MERGE TABLES INTO MASTER DATASET
# ============================================================================

print("\n" + "=" * 80)
print("STEP 6: Merging Tables into Master Dataset")
print("=" * 80)

# Start with DEMO as base (one row per case)
master = cleaned_data['DEMO'].copy()
print(f"\n📊 Base table (DEMO): {len(master):,} cases")

# Merge OUTC (outcomes) - aggregate multiple outcomes per case
outc_df = cleaned_data['OUTC'].copy()
outc_agg = outc_df.groupby('primaryid')['outc_cod'].apply(lambda x: ','.join(x)).reset_index()
outc_agg.columns = ['primaryid', 'outcomes']
master = master.merge(outc_agg, on='primaryid', how='left')
print(f"   ✓ Merged OUTC: {master['outcomes'].notna().sum():,} cases have outcome data")

# Merge INDI (indications) - aggregate multiple indications per case
indi_df = cleaned_data['INDI'].copy()
indi_agg = indi_df.groupby('primaryid')['indi_pt'].apply(lambda x: ','.join(x.astype(str))).reset_index()
indi_agg.columns = ['primaryid', 'indications']
master = master.merge(indi_agg, on='primaryid', how='left')
print(f"   ✓ Merged INDI: {master['indications'].notna().sum():,} cases have indication data")

# Merge REAC (reactions) - aggregate and count reactions
reac_df = cleaned_data['REAC'].copy()
reac_agg = reac_df.groupby('primaryid')['pt'].apply(lambda x: ','.join(x)).reset_index()
reac_agg.columns = ['primaryid', 'reactions']
reac_agg['reaction_count'] = reac_agg['reactions'].str.split(',').str.len()
master = master.merge(reac_agg, on='primaryid', how='left')
master['reaction_count'] = master['reaction_count'].fillna(0).astype(int)
print(f"   ✓ Merged REAC: {master['reactions'].notna().sum():,} cases have reactions")

# Merge THER (therapy duration) - take first duration per case
ther_df = cleaned_data['THER'].copy()
ther_agg = ther_df.groupby('primaryid').agg({
    'start_dt': 'first',
    'end_dt': 'first',
    'dur': 'mean'
}).reset_index()
master = master.merge(ther_agg, on='primaryid', how='left')
print(f"   ✓ Merged THER: {master['dur'].notna().sum():,} cases have duration data")

# Merge DRUG (steroid information) - aggregate per case
drug_df = cleaned_data['DRUG'].copy()
drug_agg = drug_df.groupby('primaryid').agg({
    'drugname': lambda x: ','.join(x.astype(str)),
    'route': lambda x: ','.join(x.dropna().astype(str).unique()),
    'dose_amt': 'mean'
}).reset_index()
drug_agg.columns = ['primaryid', 'steroid_names', 'routes', 'avg_dose']
drug_agg['multiple_steroids'] = drug_agg['steroid_names'].str.split(',').str.len() > 1
master = master.merge(drug_agg, on='primaryid', how='left')
print(f"   ✓ Merged DRUG: {len(master):,} cases with steroid info")

print(f"\n📊 Final Master Dataset:")
print(f"   Total cases: {len(master):,}")
print(f"   Total columns: {len(master.columns)}")

print("\n" + "=" * 80)
print("STEP 6 COMPLETE")
print("=" * 80)
# ============================================================================
# STEP 7: FEATURE ENGINEERING
# ============================================================================

print("\n" + "=" * 80)
print("STEP 7: Feature Engineering")
print("=" * 80)

df = master.copy()

# ----------------------------------------------------------------------------
# 7.1: Age Groups
# ----------------------------------------------------------------------------
def categorize_age(age):
    if pd.isna(age):
        return 'Unknown'
    elif age < 18:
        return 'Child (0-17)'
    elif age < 65:
        return 'Adult (18-64)'
    else:
        return 'Elderly (65+)'

df['age_group'] = df['age'].apply(categorize_age)
print(f"\n📊 Age Groups created:")
for group, count in df['age_group'].value_counts().items():
    print(f"   {group}: {count:,} ({count/len(df)*100:.1f}%)")

# ----------------------------------------------------------------------------
# 7.2: Severity Score from Outcomes
# ----------------------------------------------------------------------------
severity_mapping = {
    'DE': 5,  # Death
    'LT': 4,  # Life-Threatening
    'HO': 3,  # Hospitalization
    'DS': 3,  # Disability
    'CA': 3,  # Congenital Anomaly
    'RI': 2,  # Required Intervention
    'OT': 1   # Other Serious
}

def calculate_severity(outcomes_str):
    if pd.isna(outcomes_str):
        return 0, 'No Outcome'
    
    outcomes = str(outcomes_str).split(',')
    max_score = 0
    
    for outcome in outcomes:
        score = severity_mapping.get(outcome.strip(), 0)
        max_score = max(max_score, score)
    
    if max_score >= 5:
        level = 'Death'
    elif max_score >= 3:
        level = 'Severe (Hospitalization/Disability)'
    elif max_score >= 1:
        level = 'Serious'
    else:
        level = 'No Outcome'
    
    return max_score, level

severity_results = df['outcomes'].apply(lambda x: pd.Series(calculate_severity(x)))
df['severity_score'] = severity_results[0]
df['severity_level'] = severity_results[1]

print(f"\n📊 Severity Levels created:")
for level, count in df['severity_level'].value_counts().items():
    print(f"   {level}: {count:,} ({count/len(df)*100:.1f}%)")

# ----------------------------------------------------------------------------
# 7.3: Primary Steroid Type Classification
# ----------------------------------------------------------------------------
steroid_categories = {
    'PREDNISONE': 'Prednisone',
    'PREDNISOLONE': 'Prednisolone',
    'METHYLPREDNISOLONE': 'Methylprednisolone',
    'DEXAMETHASONE': 'Dexamethasone',
    'HYDROCORTISONE': 'Hydrocortisone',
    'CORTISONE': 'Cortisone',
    'BETAMETHASONE': 'Betamethasone',
    'TRIAMCINOLONE': 'Triamcinolone',
    'FLUTICASONE': 'Fluticasone',
    'BUDESONIDE': 'Budesonide',
    'BECLOMETHASONE': 'Beclomethasone'
}

def classify_steroid(drug_name):
    if pd.isna(drug_name):
        return 'Unknown'
    drug_upper = str(drug_name).upper()
    for key, value in steroid_categories.items():
        if key in drug_upper:
            return value
    return 'Other Steroid'

df['primary_steroid'] = df['steroid_names'].apply(
    lambda x: classify_steroid(str(x).split(',')[0] if pd.notna(x) else None)
)

print(f"\n📊 Primary Steroid Types (Top 5):")
for steroid, count in df['primary_steroid'].value_counts().head(5).items():
    print(f"   {steroid}: {count:,} ({count/len(df)*100:.1f}%)")

# ----------------------------------------------------------------------------
# 7.4: Treatment Duration (days) - Calculate from dates if dur is missing
# ----------------------------------------------------------------------------
def calculate_duration(row):
    if pd.notna(row['dur']):
        return row['dur']
    elif pd.notna(row['start_dt']) and pd.notna(row['end_dt']):
        try:
            return float(row['end_dt']) - float(row['start_dt'])
        except:
            return np.nan
    return np.nan

df['treatment_duration'] = df.apply(calculate_duration, axis=1)
# Clean unrealistic durations
df.loc[df['treatment_duration'] < 0, 'treatment_duration'] = np.nan
df.loc[df['treatment_duration'] > 3650, 'treatment_duration'] = np.nan  # >10 years

print(f"\n📊 Treatment Duration:")
print(f"   Cases with duration data: {df['treatment_duration'].notna().sum():,}")
print(f"   Mean duration: {df['treatment_duration'].mean():.1f} days")
print(f"   Median duration: {df['treatment_duration'].median():.1f} days")

# ----------------------------------------------------------------------------
# 7.5: Final Column Selection
# ----------------------------------------------------------------------------
final_columns = [
    'primaryid', 'caseid', 'age', 'age_group', 'sex', 'reporter_country',
    'primary_steroid', 'multiple_steroids', 'reaction_count',
    'severity_score', 'severity_level', 'outcomes',
    'indications', 'reactions', 'treatment_duration'
]

# Keep only columns that exist
final_columns = [col for col in final_columns if col in df.columns]
df_final = df[final_columns].copy()

print(f"\n📊 Final Feature Set:")
print(f"   Total features: {len(final_columns)}")
print(f"   Features: {final_columns}")

# ============================================================================
# STEP 8: SAVE PREPROCESSED DATA
# ============================================================================

print("\n" + "=" * 80)
print("STEP 8: Saving Preprocessed Data")
print("=" * 80)

output_path = PROCESSED_DIR / "steroid_adverse_effects_preprocessed.csv"
df_final.to_csv(output_path, index=False)

# Get file size
size_mb = output_path.stat().st_size / (1024 * 1024)

print(f"\n✅ Saved to: {output_path}")
print(f"   File size: {size_mb:.2f} MB")
print(f"   Total cases: {len(df_final):,}")
print(f"   Total features: {len(df_final.columns)}")

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "=" * 80)
print("PREPROCESSING COMPLETE - FINAL SUMMARY")
print("=" * 80)

print(f"""
📊 DATASET OVERVIEW:
   • Total steroid cases: {len(df_final):,}
   • Total features: {len(df_final.columns)}
   
📋 FEATURE LIST:
""")
for i, col in enumerate(df_final.columns, 1):
    print(f"   {i:2d}. {col}")

print(f"""
📈 KEY STATISTICS:
   • Cases with severe outcomes (Death/Hospitalization): {(df_final['severity_score'] >= 3).sum():,} ({(df_final['severity_score'] >= 3).sum()/len(df_final)*100:.1f}%)
   • Cases with multiple steroids: {df_final['multiple_steroids'].sum():,} ({df_final['multiple_steroids'].sum()/len(df_final)*100:.1f}%)
   • Average reactions per case: {df_final['reaction_count'].mean():.1f}
   • Most common steroid: {df_final['primary_steroid'].value_counts().index[0]} ({df_final['primary_steroid'].value_counts().iloc[0]:,} cases)
""")

print("=" * 80)
print("✅ Ready for Data Mining Phase!")
print("=" * 80)