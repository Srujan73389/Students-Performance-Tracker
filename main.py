import os
import argparse
import warnings
# pyrefly: ignore [missing-import]
import numpy as np
# pyrefly: ignore [missing-import]
import pandas as pd
# pyrefly: ignore [missing-import]
import matplotlib.pyplot as plt
# pyrefly: ignore [missing-import]
import seaborn as sns
import pickle

# pyrefly: ignore [missing-import]
from sklearn.preprocessing import LabelEncoder, StandardScaler
# pyrefly: ignore [missing-import]
from sklearn.feature_selection import SelectKBest, f_classif
# pyrefly: ignore [missing-import]
from sklearn.model_selection import StratifiedKFold, GridSearchCV, train_test_split, cross_val_score
# pyrefly: ignore [missing-import]
from sklearn.linear_model import LogisticRegression
# pyrefly: ignore [missing-import]
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, 
                             roc_auc_score, classification_report, confusion_matrix, 
                             roc_curve, precision_recall_curve)

# Suppress warnings
warnings.filterwarnings('ignore')

# Constants
RANDOM_STATE = 42
TEST_SIZE = 0.2
N_FOLDS = 5
TOP_K_FEATURES = 8

def status(msg):
    print(f"[*] {msg}")

def print_divider():
    print("-" * 60)

def generate_synthetic_data(filepath="students.csv"):
    """Generates a synthetic dataset mimicking the Kaggle student performance dataset."""
    status("Generating synthetic 'Students Performance in Exams' dataset...")
    np.random.seed(RANDOM_STATE)
    n_samples = 1000
    
    genders = ['female', 'male']
    races = ['group A', 'group B', 'group C', 'group D', 'group E']
    education = ["bachelor's degree", 'some college', "master's degree", 
                 "associate's degree", 'high school', 'some high school']
    lunches = ['standard', 'free/reduced']
    test_preps = ['none', 'completed']
    
    data = {
        'gender': np.random.choice(genders, n_samples),
        'race/ethnicity': np.random.choice(races, n_samples),
        'parental level of education': np.random.choice(education, n_samples),
        'lunch': np.random.choice(lunches, n_samples, p=[0.65, 0.35]),
        'test preparation course': np.random.choice(test_preps, n_samples, p=[0.65, 0.35])
    }
    
    df = pd.DataFrame(data)
    
    # Generate scores correlated with each other and some features
    base_score = np.random.normal(65, 12, n_samples)
    
    # Add adjustments based on features to make it realistic
    lunch_adj = np.where(df['lunch'] == 'standard', 5, -5)
    prep_adj = np.where(df['test preparation course'] == 'completed', 8, -3)
    
    df['math score'] = np.clip(base_score + lunch_adj + prep_adj + np.random.normal(0, 5, n_samples), 0, 100).astype(int)
    df['reading score'] = np.clip(base_score + lunch_adj + prep_adj + np.random.normal(0, 5, n_samples) + (df['gender'] == 'female')*4, 0, 100).astype(int)
    df['writing score'] = np.clip(df['reading score'] + np.random.normal(0, 4, n_samples) + (df['gender'] == 'female')*5, 0, 100).astype(int)
    
    df.to_csv(filepath, index=False)
    status(f"Dataset generated and saved to {filepath}")

def main():
    parser = argparse.ArgumentParser(description="Student Performance Prediction ML Pipeline")
    parser.add_argument("--data", type=str, default="students.csv", help="Path to dataset")
    args = parser.parse_args()
    
    sns.set_theme(style="whitegrid")
    
    print_divider()
    status("1. Data Exploration & Pre-processing")
    print_divider()
    
    # Force regenerate if dataset is too small or missing to prevent CV errors
    try:
        if not os.path.exists(args.data) or len(pd.read_csv(args.data)) < 1000:
            generate_synthetic_data(args.data)
    except Exception as e:
        status(f"Note: Regenerating dataset due to error reading it: {e}")
        generate_synthetic_data(args.data)
        
    df = pd.read_csv(args.data)
    
    print(f"Shape of dataset: {df.shape}")
    print("\nData Types:")
    print(df.dtypes)
    print("\nDescriptive Statistics:")
    print(df.describe())
    print(f"\nMissing values: \n{df.isnull().sum()}")
    print(f"\nDuplicates: {df.duplicated().sum()}")
    
    # Create target variable
    df['avg_score'] = (df['math score'] + df['reading score'] + df['writing score']) / 3
    df['Pass'] = (df['avg_score'] >= 50).astype(int)
    
    # Visualizations (EDA)
    status("Generating EDA plots...")
    fig = plt.figure(figsize=(15, 10), dpi=150)
    
    plt.subplot(2, 3, 1)
    sns.countplot(x='Pass', data=df)
    plt.title('Target Class Distribution')
    
    plt.subplot(2, 3, 2)
    sns.histplot(df['math score'], kde=True)
    plt.title('Math Score Distribution')
    
    plt.subplot(2, 3, 3)
    sns.histplot(df['reading score'], kde=True)
    plt.title('Reading Score Distribution')
    
    plt.subplot(2, 3, 4)
    sns.histplot(df['writing score'], kde=True)
    plt.title('Writing Score Distribution')
    
    plt.subplot(2, 3, 5)
    sns.countplot(x='gender', hue='Pass', data=df)
    plt.title('Pass Rate by Gender')
    
    plt.subplot(2, 3, 6)
    sns.countplot(x='test preparation course', hue='Pass', data=df)
    plt.title('Pass Rate by Test Prep')
    
    plt.tight_layout()
    plt.savefig('eda_plots.png', dpi=150)
    plt.close()
    
    # Encoding categorical features
    status("Encoding categorical features...")
    cat_cols = ['gender', 'race/ethnicity', 'parental level of education', 'lunch', 'test preparation course']
    encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le
        
    print_divider()
    status("2. Feature Engineering")
    print_divider()
    
    df['score_gap'] = df['math score'] - df['reading score']
    # prep_x_lunch: interaction
    df['prep_x_lunch'] = df['test preparation course'].astype(str) + "_" + df['lunch'].astype(str)
    
    le_interaction = LabelEncoder()
    df['prep_x_lunch'] = le_interaction.fit_transform(df['prep_x_lunch'])
    encoders['prep_x_lunch'] = le_interaction
    
    # Feature selection
    # Exclude target and the intermediate average score used to build target
    X = df.drop(['Pass', 'avg_score'], axis=1)
    y = df['Pass']
    
    status(f"Selecting top {TOP_K_FEATURES} features...")
    selector = SelectKBest(score_func=f_classif, k=TOP_K_FEATURES)
    X_selected = selector.fit_transform(X, y)
    
    selected_mask = selector.get_support()
    feature_names = X.columns[selected_mask].tolist()
    print(f"Selected features: {feature_names}")
    
    X = pd.DataFrame(X_selected, columns=feature_names)
    
    print_divider()
    status("3. Model Selection")
    print_divider()
    
    models = {
        'Logistic Regression': LogisticRegression(random_state=RANDOM_STATE, max_iter=1000),
        'Random Forest': RandomForestClassifier(random_state=RANDOM_STATE),
        'Gradient Boosting': GradientBoostingClassifier(random_state=RANDOM_STATE)
    }
    
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    
    cv_results = {}
    for name, model in models.items():
        # Using n_jobs=1 to prevent Windows multiprocessing crash in some IDEs
        scores = cross_val_score(model, X, y, cv=cv, scoring='roc_auc', n_jobs=1)
        cv_results[name] = scores.mean()
        print(f"{name} CV ROC-AUC: {scores.mean():.4f} (+/- {scores.std()*2:.4f})")
        
    # Plot model comparison
    plt.figure(figsize=(8, 5), dpi=150)
    sns.barplot(x=list(cv_results.keys()), y=list(cv_results.values()))
    plt.title('Model Comparison (CV ROC-AUC)')
    plt.ylabel('ROC-AUC Score')
    plt.ylim(0, 1.0)
    plt.tight_layout()
    plt.savefig('model_comparison.png', dpi=150)
    plt.close()
    
    best_model_name = max(cv_results, key=cv_results.get)
    status(f"Best model selected: {best_model_name}")
    
    print_divider()
    status("4. Model Training & Evaluation")
    print_divider()
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    if best_model_name == 'Logistic Regression':
        param_grid = {'C': [0.1, 1, 10]}
        base_model = LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)
    elif best_model_name == 'Random Forest':
        param_grid = {'n_estimators': [50, 100], 'max_depth': [None, 5, 10]}
        base_model = RandomForestClassifier(random_state=RANDOM_STATE)
    else:
        param_grid = {'n_estimators': [50, 100], 'learning_rate': [0.01, 0.1]}
        base_model = GradientBoostingClassifier(random_state=RANDOM_STATE)
        
    # Using n_jobs=1 to prevent Windows multiprocessing crash
    grid_search = GridSearchCV(base_model, param_grid, cv=cv, scoring='roc_auc', n_jobs=1)
    grid_search.fit(X_train_scaled, y_train)
    
    best_model = grid_search.best_estimator_
    status(f"Best parameters: {grid_search.best_params_}")
    
    y_pred = best_model.predict(X_test_scaled)
    y_pred_proba = best_model.predict_proba(X_test_scaled)[:, 1]
    
    # Metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    
    print("\nFinal Test Metrics:")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Evaluation plots
    status("Generating evaluation dashboard...")
    fig = plt.figure(figsize=(15, 10), dpi=150)
    
    # 1. Confusion Matrix
    plt.subplot(2, 2, 1)
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    
    # 2. ROC Curve
    plt.subplot(2, 2, 2)
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    plt.plot(fpr, tpr, label=f'AUC = {roc_auc:.3f}')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.title('ROC Curve')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.legend()
    
    # 3. Precision-Recall Curve
    plt.subplot(2, 2, 3)
    precision_curve, recall_curve, _ = precision_recall_curve(y_test, y_pred_proba)
    plt.plot(recall_curve, precision_curve)
    plt.title('Precision-Recall Curve')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    
    # 4. Probabilities Histogram
    plt.subplot(2, 2, 4)
    sns.histplot(y_pred_proba, bins=20, kde=True)
    plt.title('Predicted Probabilities Distribution')
    plt.xlabel('Probability of Pass')
    
    plt.tight_layout()
    plt.savefig('evaluation_plots.png', dpi=150)
    plt.close()
    
    # Feature Importances
    if hasattr(best_model, 'feature_importances_'):
        status("Generating feature importance plot...")
        importances = best_model.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        plt.figure(figsize=(10, 6), dpi=150)
        sns.barplot(x=importances[indices], y=np.array(feature_names)[indices])
        plt.title('Feature Importances')
        plt.tight_layout()
        plt.savefig('feature_importance.png', dpi=150)
        plt.close()
    elif hasattr(best_model, 'coef_'):
        status("Generating feature importance (coefficients) plot...")
        importances = np.abs(best_model.coef_[0])
        indices = np.argsort(importances)[::-1]
        
        plt.figure(figsize=(10, 6), dpi=150)
        sns.barplot(x=importances[indices], y=np.array(feature_names)[indices])
        plt.title('Feature Importances (Absolute Coefficients)')
        plt.tight_layout()
        plt.savefig('feature_importance.png', dpi=150)
        plt.close()
        
    # Save artifacts
    artifacts = {
        'model': best_model,
        'scaler': scaler,
        'encoders': encoders,
        'feature_names': feature_names
    }
    with open('student_artifacts.pkl', 'wb') as f:
        pickle.dump(artifacts, f)
        
    status("Pipeline completed successfully. Artifacts saved to student_artifacts.pkl")

if __name__ == "__main__":
    main()
