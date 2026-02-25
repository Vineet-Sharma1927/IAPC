import pandas as pd
import numpy as np
import joblib
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, recall_score, f1_score, confusion_matrix, roc_auc_score, classification_report

# --- CONFIGURATION ---
# Models to train
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
}

def train_and_evaluate():
    print(">>> 1. Loading Processed Data...")
    try:
        X_train = pd.read_csv('X_train.csv')
        y_train = pd.read_csv('y_train.csv').values.ravel()
        X_test = pd.read_csv('X_test.csv')
        y_test = pd.read_csv('y_test.csv').values.ravel()
    except FileNotFoundError:
        print("Error: Processed files not found. Run step1_preprocessing.py first.")
        return

    best_model = None
    best_recall = 0
    best_name = ""

    print("\n>>> 2. Training & Evaluating Models...")
    print(f"{'Model':<20} | {'Accuracy':<10} | {'Recall (Stroke)':<15} | {'AUC-ROC':<10}")
    print("-" * 65)

    for name, model in models.items():
        # Train on the BALANCED training set
        model.fit(X_train, y_train)
        
        # Predict on the IMBALANCED test set (The real world)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred
        
        # Calculate Metrics
        acc = accuracy_score(y_test, y_pred)
        # Recall is CRITICAL: It measures "Did we catch the stroke?"
        recall = recall_score(y_test, y_pred) 
        auc = roc_auc_score(y_test, y_prob)
        
        print(f"{name:<20} | {acc:.2%}     | {recall:.2%}          | {auc:.4f}")

        # Save the champion (Prioritizing Recall/AUC over Accuracy)
        if recall > best_recall:
            best_recall = recall
            best_model = model
            best_name = name

        # Detailed Report for the user to inspect
        if name == "XGBoost": # Or whichever you prefer to see in detail
            print(f"\n--- Detailed Report for {name} ---")
            print(confusion_matrix(y_test, y_pred))
            print(classification_report(y_test, y_pred))

    print("-" * 65)
    print(f"WINNER: {best_name} (Best Recall: {best_recall:.2%})")

    # --- STEP 3: SAVE THE BEST MODEL ---
    print(f"\n>>> 3. Saving {best_name} as 'best_model.pkl'...")
    joblib.dump(best_model, 'best_model.pkl')
    print("Model saved successfully. You are ready for the Web App.")

if __name__ == "__main__":
    train_and_evaluate()