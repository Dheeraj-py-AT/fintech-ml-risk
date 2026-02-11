"""
Data Preprocessing Module
-------------------------
This file handles:
1. Loading the German Credit dataset
2. Cleaning and preparing data
3. Splitting into train/test sets
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


def load_german_credit_data():
    """
    Load the German Credit dataset from UCI repository
    
    Returns:
        df: DataFrame with all features and target
    """
    # Column names for German Credit Data
    column_names = [
        'checking_status', 'duration', 'credit_history', 'purpose', 
        'credit_amount', 'savings_status', 'employment', 
        'installment_commitment', 'personal_status', 'other_parties',
        'residence_since', 'property_magnitude', 'age', 
        'other_payment_plans', 'housing', 'existing_credits',
        'job', 'num_dependents', 'own_telephone', 'foreign_worker', 'class'
    ]
    
    # Load data from UCI repository
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data"
    
    try:
        df = pd.read_csv(url, sep=' ', names=column_names)
        print(f"✓ Data loaded successfully: {df.shape[0]} rows, {df.shape[1]} columns")
        return df
    except Exception as e:
        print(f"✗ Error loading data: {e}")
        return None


def preprocess_data(df):
    """
    Clean and prepare data for modeling
    
    Steps:
    1. Convert target variable (1=Good, 2=Bad) to (1=Good, 0=Bad)
    2. Encode categorical variables
    3. Handle missing values (if any)
    
    Args:
        df: Raw DataFrame
        
    Returns:
        X: Features
        y: Target variable
        feature_names: List of feature names
    """
    # Make a copy to avoid modifying original
    df = df.copy()
    
    # Convert target: Original has 1=Good, 2=Bad
    # We want: 1=Good (no default), 0=Bad (default)
    df['target'] = df['class'].apply(lambda x: 0 if x == 2 else 1)
    
    # Separate features and target
    X = df.drop(['class', 'target'], axis=1)
    y = df['target']
    
    # Encode categorical variables
    # LabelEncoder converts text categories to numbers
    label_encoders = {}
    categorical_columns = X.select_dtypes(include=['object']).columns
    
    for col in categorical_columns:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        label_encoders[col] = le
    
    print(f"✓ Preprocessing complete")
    print(f"  - Features: {X.shape[1]}")
    print(f"  - Samples: {X.shape[0]}")
    print(f"  - Good credit: {y.sum()} ({y.sum()/len(y)*100:.1f}%)")
    print(f"  - Bad credit: {len(y)-y.sum()} ({(len(y)-y.sum())/len(y)*100:.1f}%)")
    
    return X, y, list(X.columns), label_encoders


def split_data(X, y, test_size=0.2, random_state=42):
    """
    Split data into training and testing sets
    
    Args:
        X: Features
        y: Target
        test_size: Proportion for test set (default 20%)
        random_state: Random seed for reproducibility
        
    Returns:
        X_train, X_test, y_train, y_test
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=test_size, 
        random_state=random_state,
        stratify=y  # Ensures same proportion of good/bad in both sets
    )
    
    print(f"✓ Data split complete")
    print(f"  - Training set: {X_train.shape[0]} samples")
    print(f"  - Test set: {X_test.shape[0]} samples")
    
    return X_train, X_test, y_train, y_test


# Main execution for testing this module
if __name__ == "__main__":
    print("=" * 60)
    print("TESTING DATA PREPROCESSING MODULE")
    print("=" * 60)
    
    # Load data
    df = load_german_credit_data()
    
    if df is not None:
        # Preprocess
        X, y, feature_names, encoders = preprocess_data(df)
        
        # Split
        X_train, X_test, y_train, y_test = split_data(X, y)
        
        print("\n✓ All preprocessing tests passed!")