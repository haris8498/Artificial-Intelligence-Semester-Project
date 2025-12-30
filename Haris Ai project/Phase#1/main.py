import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier

# Try importing boosting libraries, handle if not installed yet
try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

try:
    from lightgbm import LGBMClassifier
except ImportError:
    LGBMClassifier = None

try:
    from catboost import CatBoostClassifier
except ImportError:
    CatBoostClassifier = None

from data_processing import get_train_test_data
from decision_tree import DecisionTreeClassifier as CustomDecisionTree

def evaluate_model(model, X_train, X_test, y_train, y_test, name="Model"):
    print(f"Training {name}...")
    start_time = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start_time
    
    preds = model.predict(X_test)
    
    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds, zero_division=0)
    rec = recall_score(y_test, preds, zero_division=0)
    f1 = f1_score(y_test, preds, zero_division=0)
    
    print(f"Done. Accuracy: {acc:.4f}, Time: {train_time:.2f}s")
    
    return {
        "Model": name,
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1-score": f1
    }, preds

def main():
    print("Loading Data...")
    X_train, X_test, y_train, y_test, feature_names = get_train_test_data('spam.csv', max_features=200)
    print(f"Data Loaded. Training samples: {X_train.shape[0]}, Features: {X_train.shape[1]}")

    results = []

    # 1. Custom Decision Tree
    print("\n--- Phase 1: Custom Decision Tree (From Scratch) ---")
    custom_dt = CustomDecisionTree(max_depth=5, min_samples_split=10)
    res, custom_preds = evaluate_model(custom_dt, X_train, X_test, y_train, y_test, name="Custom DT (Scratch)")
    results.append(res)
    
    print("\nVisualizing Custom Decision Tree (Top levels):")
    try:
        custom_dt.print_tree(feature_names=feature_names)
    except Exception as e:
        print(f"Could not print tree: {e}")

    # Confusion Matrix for Custom DT
    cm = confusion_matrix(y_test, custom_preds)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Ham', 'Spam'], yticklabels=['Ham', 'Spam'])
    plt.title('Confusion Matrix - Custom Decision Tree')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig('confusion_matrix_custom_dt.png')
    print("Confusion matrix saved as 'confusion_matrix_custom_dt.png'")

    # 2. Comparison Models
    print("\n--- Comparison Models ---")
    
    models = [
        ("DecisionTreeClassifier", DecisionTreeClassifier(max_depth=10, random_state=42)),
        ("RandomForest", RandomForestClassifier(n_estimators=100, random_state=42)),
        ("Extra Trees", ExtraTreesClassifier(n_estimators=100, random_state=42)),
        ("Gradient Boosting", GradientBoostingClassifier(random_state=42)),
    ]

    if XGBClassifier:
        models.append(("XGBoost", XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)))
    else:
        print("XGBoost not installed.")

    if LGBMClassifier:
        models.append(("LightGBM", LGBMClassifier(random_state=42, verbose=-1)))
    else:
        print("LightGBM not installed.")

    if CatBoostClassifier:
        models.append(("CatBoost", CatBoostClassifier(verbose=0, random_state=42)))
    else:
        print("CatBoost not installed.")

    for name, clf in models:
        res, _ = evaluate_model(clf, X_train, X_test, y_train, y_test, name=name)
        results.append(res)

    # 3. Final Comparison Table
    print("\n\n--- Final Model Comparison ---")
    results_df = pd.DataFrame(results)
    results_df = results_df[["Model", "Accuracy", "Precision", "Recall", "F1-score"]]
    print(results_df.to_string(index=False))
    
    # Save to CSV
    results_df.to_csv("model_comparison_results.csv", index=False)
    print("\nResults saved to 'model_comparison_results.csv'")

if __name__ == "__main__":
    main()
