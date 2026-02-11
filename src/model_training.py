"""
Model Training Module
---------------------
This file handles:
1. Training XGBoost classifier
2. Evaluating model performance
3. Saving the trained model
"""

import xgboost as xgb
import pickle
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score
import numpy as np


def train_xgboost_model(X_train, y_train, params=None):
    """
    Train XGBoost classifier for credit scoring
    
    Args:
        X_train: Training features
        y_train: Training target
        params: Optional dictionary of XGBoost parameters
        
    Returns:
        model: Trained XGBoost model
    """
    # Default parameters if none provided
    if params is None:
        params = {
            'max_depth': 5,              # Maximum tree depth (prevents overfitting)
            'learning_rate': 0.1,        # Step size for updates
            'n_estimators': 100,         # Number of trees
            'objective': 'binary:logistic',  # Binary classification
            'random_state': 42,          # For reproducibility
            'eval_metric': 'logloss'     # Evaluation metric
        }
    
    print("=" * 60)
    print("TRAINING XGBOOST MODEL")
    print("=" * 60)
    print(f"Parameters: {params}")
    
    # Initialize and train the model
    model = xgb.XGBClassifier(**params)
    model.fit(X_train, y_train, verbose=False)
    
    print("✓ Model training complete!")
    
    return model


def evaluate_model(model, X_train, y_train, X_test, y_test):
    """
    Evaluate model performance on both training and test sets
    
    Args:
        model: Trained XGBoost model
        X_train, y_train: Training data
        X_test, y_test: Test data
        
    Returns:
        metrics: Dictionary containing all performance metrics
    """
    print("\n" + "=" * 60)
    print("MODEL EVALUATION")
    print("=" * 60)
    
    # Make predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    # Predict probabilities (for ROC-AUC)
    y_train_pred_proba = model.predict_proba(X_train)[:, 1]
    y_test_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Calculate metrics for training set
    train_metrics = {
        'accuracy': accuracy_score(y_train, y_train_pred),
        'precision': precision_score(y_train, y_train_pred),
        'recall': recall_score(y_train, y_train_pred),
        'f1_score': f1_score(y_train, y_train_pred),
        'roc_auc': roc_auc_score(y_train, y_train_pred_proba)
    }
    
    # Calculate metrics for test set
    test_metrics = {
        'accuracy': accuracy_score(y_test, y_test_pred),
        'precision': precision_score(y_test, y_test_pred),
        'recall': recall_score(y_test, y_test_pred),
        'f1_score': f1_score(y_test, y_test_pred),
        'roc_auc': roc_auc_score(y_test, y_test_pred_proba)
    }
    
    # Print results
    print("\n📊 TRAINING SET PERFORMANCE:")
    print(f"  Accuracy:  {train_metrics['accuracy']:.4f} ({train_metrics['accuracy']*100:.2f}%)")
    print(f"  Precision: {train_metrics['precision']:.4f}")
    print(f"  Recall:    {train_metrics['recall']:.4f}")
    print(f"  F1-Score:  {train_metrics['f1_score']:.4f}")
    print(f"  ROC-AUC:   {train_metrics['roc_auc']:.4f}")
    
    print("\n📊 TEST SET PERFORMANCE:")
    print(f"  Accuracy:  {test_metrics['accuracy']:.4f} ({test_metrics['accuracy']*100:.2f}%)")
    print(f"  Precision: {test_metrics['precision']:.4f}")
    print(f"  Recall:    {test_metrics['recall']:.4f}")
    print(f"  F1-Score:  {test_metrics['f1_score']:.4f}")
    print(f"  ROC-AUC:   {test_metrics['roc_auc']:.4f}")
    
    # Confusion Matrix for test set
    cm = confusion_matrix(y_test, y_test_pred)
    print("\n📋 CONFUSION MATRIX (Test Set):")
    print(f"                Predicted")
    print(f"                Bad   Good")
    print(f"  Actual Bad    {cm[0,0]:3d}   {cm[0,1]:3d}")
    print(f"  Actual Good   {cm[1,0]:3d}   {cm[1,1]:3d}")
    
    # Classification Report
    print("\n📄 DETAILED CLASSIFICATION REPORT (Test Set):")
    print(classification_report(y_test, y_test_pred, 
                                target_names=['Bad Credit (0)', 'Good Credit (1)']))
    
    # Return all metrics
    return {
        'train': train_metrics,
        'test': test_metrics,
        'confusion_matrix': cm,
        'predictions': {
            'y_test_pred': y_test_pred,
            'y_test_pred_proba': y_test_pred_proba
        }
    }


def save_model(model, filepath='outputs/xgboost_model.pkl'):
    """
    Save trained model to disk
    
    Args:
        model: Trained XGBoost model
        filepath: Path where to save the model
    """
    import os
    
    # Create outputs directory if it doesn't exist
    os.makedirs('outputs', exist_ok=True)
    
    # Save model using pickle
    with open(filepath, 'wb') as f:
        pickle.dump(model, f)
    
    print(f"\n✓ Model saved to: {filepath}")


def load_model(filepath='outputs/xgboost_model.pkl'):
    """
    Load trained model from disk
    
    Args:
        filepath: Path to saved model
        
    Returns:
        model: Loaded XGBoost model
    """
    with open(filepath, 'rb') as f:
        model = pickle.load(f)
    
    print(f"✓ Model loaded from: {filepath}")
    return model


# Main execution for testing this module
if __name__ == "__main__":
    # Import data preprocessing functions
    from data_preprocessing import load_german_credit_data, preprocess_data, split_data
    
    print("=" * 60)
    print("TESTING MODEL TRAINING MODULE")
    print("=" * 60)
    
    # Step 1: Load and preprocess data
    print("\n1. Loading data...")
    df = load_german_credit_data()
    
    if df is not None:
        # Step 2: Preprocess
        print("\n2. Preprocessing data...")
        X, y, feature_names, encoders = preprocess_data(df)
        
        # Step 3: Split data
        print("\n3. Splitting data...")
        X_train, X_test, y_train, y_test = split_data(X, y)
        
        # Step 4: Train model
        print("\n4. Training model...")
        model = train_xgboost_model(X_train, y_train)
        
        # Step 5: Evaluate model
        print("\n5. Evaluating model...")
        metrics = evaluate_model(model, X_train, y_train, X_test, y_test)
        
        # Step 6: Save model
        print("\n6. Saving model...")
        save_model(model)
        
        print("\n" + "=" * 60)
        print("✓ ALL TESTS PASSED!")
        print("=" * 60)