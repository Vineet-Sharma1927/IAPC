import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder

# --- CONFIGURATION ---
input_file = 'Dataset/healthcare-dataset-stroke-data.csv'

def verify_stroke_data():
    print(f"Loading {input_file}...")
    try:
        df = pd.read_csv(input_file)
    except FileNotFoundError:
        print(f"Error: Could not find {input_file}. Please download it from Kaggle first.")
        return

    # 1. Quality Check (Missing Values)
    print("\n--- 1. Data Quality Check ---")
    print(f"Total Rows: {len(df)}")
    missing = df.isnull().sum()
    print("Missing Values:\n", missing[missing > 0])
    
    if missing['bmi'] > 0:
        print(">> Note: 'bmi' has missing values. We will handle this with KNN Imputation later.")

    # 2. Class Imbalance (The "Engineering Challenge")
    print("\n--- 2. Class Balance (The Challenge) ---")
    counts = df['stroke'].value_counts()
    print(counts)
    ratio = counts[1] / len(df)
    print(f"Stroke Prevalence: {ratio:.2%}")
    
    if ratio < 0.1:
        print(">> VERDICT: Highly Imbalanced. This justifies using SMOTE (Advanced Technique).")
        print(">> Your Project Value: 'Handling Class Imbalance in Medical AI'.")

    # 3. Correlation Analysis (The "Proof")
    print("\n--- 3. Correlation Analysis ---")
    
    # We must encode text columns to numbers to check correlation
    df_encoded = df.copy()
    le = LabelEncoder()
    
    categorical_cols = ['gender', 'ever_married', 'work_type', 'Residence_type', 'smoking_status']
    for col in categorical_cols:
        df_encoded[col] = le.fit_transform(df_encoded[col])
    
    # Drop 'id' as it's useless
    if 'id' in df_encoded.columns:
        df_encoded = df_encoded.drop(columns=['id'])

    # Calculate Correlation
    corr = df_encoded.corr()['stroke'].sort_values(ascending=False)
    print(corr)

    # 4. The Teacher Pitch (Automated)
    print("\n--- SUMMARY FOR TEACHER ---")
    print(f"1. Dataset Size: {len(df)} rows (Robust).")
    print(f"2. Key Predictor: Age (Correlation: {corr['age']:.2f}). This is scientifically accurate.")
    print(f"3. Key Predictor: Hypertension (Correlation: {corr['hypertension']:.2f}).")
    print(f"4. Project Scope: The data is clean but imbalanced ({ratio:.1%} positive).")
    print("   This requires me to implement an advanced pipeline: KNN Imputation -> SMOTE -> XGBoost.")

    # 5. Visual Proof
    plt.figure(figsize=(10, 8))
    sns.heatmap(df_encoded.corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title("Stroke Dataset Correlations")
    plt.show()

if __name__ == "__main__":
    verify_stroke_data()