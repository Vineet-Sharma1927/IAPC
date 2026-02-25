import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
import joblib  # To save our scalers for the final app

# --- CONFIGURATION ---
input_file = 'Dataset/healthcare-dataset-stroke-data.csv'

def process_data():
    print(">>> 1. Loading Data...")
    try:
        df = pd.read_csv(input_file)
    except FileNotFoundError:
        print("Error: Dataset not found. Download 'healthcare-dataset-stroke-data.csv' from Kaggle.")
        return

    # Drop ID (It's noise)
    df = df.drop(columns=['id'])
    
    # Handle "Other" gender (There is usually 1 row with 'Other' that breaks things)
    df = df[df['gender'] != 'Other']

    print(f"Original Shape: {df.shape}")

    # --- STEP 2: ENCODING CATEGORICAL DATA ---
    # We use One-Hot Encoding for categories (Gender, Work, Residence, Smoking)
    # drop_first=True prevents collinearity (Male=1 implies Female=0)
    print(">>> 2. Encoding Categorical Variables...")
    df_encoded = pd.get_dummies(df, drop_first=True)
    
    print(f"Shape after Encoding: {df_encoded.shape}")

    # --- STEP 3: HANDLING MISSING BMI (KNN IMPUTATION) ---
    print(">>> 3. Handling Missing BMI with KNN Imputation...")
    imputer = KNNImputer(n_neighbors=5)
    df_imputed = pd.DataFrame(imputer.fit_transform(df_encoded), columns=df_encoded.columns)

    # --- STEP 4: TRAIN / TEST SPLIT (CRITICAL) ---
    print(">>> 4. Splitting Data (80% Train, 20% Test)...")
    X = df_imputed.drop('stroke', axis=1)
    y = df_imputed['stroke']

    # Stratify=y ensures we keep the same % of stroke patients in both sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"Training Set (Before SMOTE): {y_train.value_counts().to_dict()}")

    # --- STEP 5: SMOTE (BALANCE THE TRAINING SET) ---
    print(">>> 5. Applying SMOTE to TRAINING set only...")
    smote = SMOTE(random_state=42)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

    print(f"Training Set (After SMOTE): {y_train_resampled.value_counts().to_dict()}")
    print("(Notice how Stroke=0 and Stroke=1 are now EQUAL)")

    # --- STEP 6: SCALING (Standardization) ---
    # Tree models (XGBoost) don't strictly need this, but it helps SHAP and other models
    print(">>> 6. Scaling Features...")
    scaler = StandardScaler()
    X_train_final = pd.DataFrame(scaler.fit_transform(X_train_resampled), columns=X.columns)
    X_test_final = pd.DataFrame(scaler.transform(X_test), columns=X.columns)
    
    # Save the scaler for later use in the web app
    joblib.dump(scaler, 'scaler.pkl')

    # --- STEP 7: SAVE PROCESSED DATA ---
    print(">>> 7. Saving Processed Files...")
    X_train_final.to_csv('X_train.csv', index=False)
    y_train_resampled.to_csv('y_train.csv', index=False)
    X_test_final.to_csv('X_test.csv', index=False)
    y_test.to_csv('y_test.csv', index=False)

    print("\nSUCCESS! Data is ready for Model Training.")
    print("Files created: X_train.csv, y_train.csv, X_test.csv, y_test.csv, scaler.pkl")

if __name__ == "__main__":
    process_data()