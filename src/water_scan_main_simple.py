# water_scan_main_simple.py
import os
import sys

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from imblearn.over_sampling import SMOTE
import optuna

def load_and_clean_data(data_path):
    """Load and clean the water potability dataset."""
    df = pd.read_csv(data_path)
    
    # Handle missing values
    df = df.fillna(df.median())
    
    return df

def split_data(df, target='Potability'):
    """Split data into training and testing sets."""
    X = df.drop(target, axis=1)
    y = df[target]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    return X_train, X_test, y_train, y_test

def apply_smote(X_train, y_train):
    """Apply SMOTE to balance the classes."""
    smote = SMOTE(random_state=42)
    X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
    
    return X_train_balanced, y_train_balanced

def objective(trial, X_train, X_test, y_train, y_test):
    """Optuna objective function for hyperparameter optimization."""
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 50, 300),
        'max_depth': trial.suggest_int('max_depth', 3, 20),
        'min_samples_split': trial.suggest_int('min_samples_split', 2, 10),
        'random_state': 42
    }
    
    model = RandomForestClassifier(**params)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    return accuracy

def main():
    """
    Simplified version of the water potability classification pipeline.
    """
    print("🚀 Starting Water Scan AI - Simplified Version")
    print("=" * 50)
    
    # Load and preprocess data
    print("📊 Loading and preprocessing data...")
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, 'data', 'water_potability.csv')
    
    df = load_and_clean_data(data_path)
    print(f"Dataset shape: {df.shape}")
    print(f"Target distribution:\n{df['Potability'].value_counts()}")
    
    # Split data
    print("\n🔀 Splitting data into train/test sets...")
    X_train, X_test, y_train, y_test = split_data(df)
    print(f"Training set: {X_train.shape}")
    print(f"Testing set: {X_test.shape}")
    
    # Apply SMOTE
    print("\n⚖️ Applying SMOTE for class balancing...")
    X_train_balanced, y_train_balanced = apply_smote(X_train, y_train)
    print(f"Balanced training set: {X_train_balanced.shape}")
    print(f"Balanced target distribution:\n{pd.Series(y_train_balanced).value_counts()}")
    
    # Optimize hyperparameters with Optuna
    print("\n🔍 Optimizing hyperparameters with Optuna...")
    study = optuna.create_study(direction='maximize')
    study.optimize(
        lambda trial: objective(trial, X_train_balanced, X_test, y_train_balanced, y_test),
        n_trials=20
    )
    
    print(f"Best trial: {study.best_trial.value:.4f}")
    print(f"Best parameters: {study.best_trial.params}")
    
    # Train final model with best parameters
    print("\n🎯 Training final model with best parameters...")
    best_model = RandomForestClassifier(**study.best_trial.params, random_state=42)
    best_model.fit(X_train_balanced, y_train_balanced)
    
    # Evaluate model
    print("\n📈 Evaluating model performance...")
    y_pred = best_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"Final Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Feature importance
    print("\n🔝 Feature Importance:")
    feature_importance = pd.DataFrame({
        'feature': X_train.columns,
        'importance': best_model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    for idx, row in feature_importance.head(10).iterrows():
        print(f"{row['feature']}: {row['importance']:.4f}")
    
    print("\n✅ Water Scan AI completed successfully!")
    print("=" * 50)

if __name__ == '__main__':
    main() 