"""
Explainability Module
---------------------
This file handles:
1. SHAP (SHapley Additive exPlanations) analysis
2. Feature importance visualization
3. Individual prediction explanations
4. Reducing regulatory and transparency risks
"""

import shap
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os


def calculate_shap_values(model, X_train, X_test):
    """
    Calculate SHAP values for model explanations
    
    SHAP explains predictions by showing how much each feature
    contributed to moving the prediction away from the base value.
    
    Args:
        model: Trained XGBoost model
        X_train: Training features (used as background data)
        X_test: Test features (what we want to explain)
        
    Returns:
        explainer: SHAP explainer object
        shap_values: SHAP values for test set
    """
    print("=" * 60)
    print("CALCULATING SHAP VALUES")
    print("=" * 60)
    print("This may take a minute...")
    
    # Create SHAP explainer
    # TreeExplainer is optimized for tree-based models like XGBoost
    explainer = shap.TreeExplainer(model)
    
    # Calculate SHAP values for test set
    shap_values = explainer.shap_values(X_test)
    
    print("✓ SHAP values calculated!")
    print(f"  - Shape: {shap_values.shape}")
    print(f"  - Base value: {explainer.expected_value:.4f}")
    
    return explainer, shap_values


def plot_feature_importance(shap_values, X_test, feature_names, top_n=10):
    """
    Create global feature importance plot
    
    Shows which features are most important overall across all predictions.
    This helps answer: "What factors matter most in credit decisions?"
    
    Args:
        shap_values: SHAP values from explainer
        X_test: Test features
        feature_names: List of feature names
        top_n: Number of top features to show
    """
    print("\n" + "=" * 60)
    print("GLOBAL FEATURE IMPORTANCE")
    print("=" * 60)
    
    # Create outputs directory if it doesn't exist
    os.makedirs('outputs', exist_ok=True)
    
    # Calculate mean absolute SHAP value for each feature
    shap_importance = np.abs(shap_values).mean(axis=0)
    
    # Create DataFrame and sort
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': shap_importance
    }).sort_values('Importance', ascending=False)
    
    # Print top features
    print(f"\n🏆 TOP {top_n} MOST IMPORTANT FEATURES:")
    for i, row in importance_df.head(top_n).iterrows():
        print(f"  {row['Feature']:25s}: {row['Importance']:.4f}")
    
    # Create bar plot
    plt.figure(figsize=(10, 6))
    top_features = importance_df.head(top_n)
    plt.barh(range(len(top_features)), top_features['Importance'], color='steelblue')
    plt.yticks(range(len(top_features)), top_features['Feature'])
    plt.xlabel('Mean |SHAP Value| (Average Impact on Model Output)', fontsize=11)
    plt.title('Global Feature Importance - What Matters Most in Credit Decisions?', 
              fontsize=13, fontweight='bold')
    plt.gca().invert_yaxis()  # Highest at top
    plt.tight_layout()
    
    # Save plot
    plt.savefig('outputs/shap_feature_importance.png', dpi=300, bbox_inches='tight')
    print(f"\n✓ Plot saved: outputs/shap_feature_importance.png")
    plt.close()


def plot_summary_plot(shap_values, X_test, feature_names):
    """
    Create SHAP summary plot (beeswarm plot)
    
    Shows:
    - Which features are most important (vertical position)
    - Impact direction: red = high feature value pushes prediction higher
                       blue = low feature value pushes prediction higher
    
    Args:
        shap_values: SHAP values from explainer
        X_test: Test features
        feature_names: List of feature names
    """
    print("\n" + "=" * 60)
    print("SHAP SUMMARY PLOT")
    print("=" * 60)
    
    # Create summary plot
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_test, feature_names=feature_names, 
                      show=False, plot_size=(10, 8))
    plt.title('SHAP Summary Plot - Feature Impact Distribution', 
              fontsize=13, fontweight='bold', pad=20)
    plt.tight_layout()
    
    # Save plot
    plt.savefig('outputs/shap_summary_plot.png', dpi=300, bbox_inches='tight')
    print("✓ Plot saved: outputs/shap_summary_plot.png")
    plt.close()


def explain_single_prediction(explainer, shap_values, X_test, feature_names, 
                              customer_index=0, y_test=None, y_pred=None):
    """
    Explain a single customer's credit decision
    
    This is crucial for:
    - Regulatory compliance (explaining rejections)
    - Customer service (answering "why was I rejected?")
    - Model debugging (understanding individual predictions)
    
    Args:
        explainer: SHAP explainer object
        shap_values: SHAP values
        X_test: Test features
        feature_names: List of feature names
        customer_index: Which customer to explain (default: first one)
        y_test: Actual labels (optional)
        y_pred: Predicted labels (optional)
    """
    print("\n" + "=" * 60)
    print(f"INDIVIDUAL PREDICTION EXPLANATION - Customer #{customer_index}")
    print("=" * 60)
    
    # Get customer data
    customer_features = X_test.iloc[customer_index]
    customer_shap = shap_values[customer_index]
    base_value = explainer.expected_value
    
    # Print prediction info
    if y_test is not None and y_pred is not None:
        actual = "Good Credit" if y_test.iloc[customer_index] == 1 else "Bad Credit"
        predicted = "Good Credit" if y_pred[customer_index] == 1 else "Bad Credit"
        print(f"\n📋 Customer Information:")
        print(f"  Actual:    {actual}")
        print(f"  Predicted: {predicted}")
        print(f"  Match: {'✓' if y_test.iloc[customer_index] == y_pred[customer_index] else '✗'}")
    
    # Show top contributing features
    feature_contributions = pd.DataFrame({
        'Feature': feature_names,
        'Value': customer_features.values,
        'SHAP Value': customer_shap
    })
    feature_contributions['Abs SHAP'] = np.abs(feature_contributions['SHAP Value'])
    feature_contributions = feature_contributions.sort_values('Abs SHAP', ascending=False)
    
    print(f"\n🔍 TOP 5 FACTORS IN THIS DECISION:")
    for i, row in feature_contributions.head(5).iterrows():
        direction = "increases" if row['SHAP Value'] > 0 else "decreases"
        print(f"  {row['Feature']:25s} = {row['Value']:8.2f}  →  {direction} approval by {abs(row['SHAP Value']):.4f}")
    
    # Create waterfall plot
    plt.figure(figsize=(10, 6))
    shap.plots._waterfall.waterfall_legacy(
        base_value, 
        customer_shap, 
        feature_names=feature_names,
        max_display=10,
        show=False
    )
    plt.title(f'Why Was Customer #{customer_index} {"Approved" if y_pred is not None and y_pred[customer_index] == 1 else "Rejected"}?',
              fontsize=13, fontweight='bold')
    plt.tight_layout()
    
    # Save plot
    plt.savefig(f'outputs/shap_explanation_customer_{customer_index}.png', 
                dpi=300, bbox_inches='tight')
    print(f"\n✓ Plot saved: outputs/shap_explanation_customer_{customer_index}.png")
    plt.close()


def generate_explanation_report(feature_names, shap_values, X_test, 
                               y_test=None, y_pred=None, num_examples=3):
    """
    Generate text explanations for multiple customers
    
    Useful for:
    - Batch processing explanations
    - Regulatory reporting
    - Customer communication templates
    
    Args:
        feature_names: List of feature names
        shap_values: SHAP values
        X_test: Test features
        y_test: Actual labels (optional)
        y_pred: Predicted labels (optional)
        num_examples: Number of examples to generate
    """
    print("\n" + "=" * 60)
    print("GENERATING EXPLANATION REPORT")
    print("=" * 60)
    
    report = []
    report.append("=" * 70)
    report.append("CREDIT DECISION EXPLANATION REPORT")
    report.append("=" * 70)
    report.append("")
    
    # Find some rejected customers to explain
    if y_pred is not None:
        rejected_indices = np.where(y_pred == 0)[0][:num_examples]
    else:
        rejected_indices = range(num_examples)
    
    for idx in rejected_indices:
        customer_features = X_test.iloc[idx]
        customer_shap = shap_values[idx]
        
        report.append(f"\nCustomer #{idx}:")
        report.append("-" * 70)
        
        if y_test is not None and y_pred is not None:
            actual = "Good" if y_test.iloc[idx] == 1 else "Bad"
            predicted = "APPROVED" if y_pred[idx] == 1 else "REJECTED"
            report.append(f"Decision: {predicted} | Actual Risk: {actual}")
        
        # Top 3 reasons
        feature_contributions = pd.DataFrame({
            'Feature': feature_names,
            'Value': customer_features.values,
            'SHAP': customer_shap
        })
        feature_contributions['Abs SHAP'] = np.abs(feature_contributions['SHAP'])
        top_factors = feature_contributions.sort_values('Abs SHAP', ascending=False).head(3)
        
        report.append("\nKey Factors:")
        for i, (_, row) in enumerate(top_factors.iterrows(), 1):
            impact = "positive" if row['SHAP'] > 0 else "negative"
            report.append(f"  {i}. {row['Feature']} ({row['Value']:.2f}) had {impact} impact")
        
        report.append("")
    
    # Save report
    report_text = "\n".join(report)
    with open('outputs/explanation_report.txt', 'w') as f:
        f.write(report_text)
    
    print(report_text)
    print("\n✓ Report saved: outputs/explanation_report.txt")


# Main execution for testing this module
if __name__ == "__main__":
    from data_preprocessing import load_german_credit_data, preprocess_data, split_data
    from model_training import load_model
    
    print("=" * 60)
    print("TESTING EXPLAINABILITY MODULE")
    print("=" * 60)
    
    # Load data
    print("\n1. Loading data...")
    df = load_german_credit_data()
    X, y, feature_names, encoders = preprocess_data(df)
    X_train, X_test, y_train, y_test = split_data(X, y)
    
    # Load trained model
    print("\n2. Loading trained model...")
    model = load_model('outputs/xgboost_model.pkl')
    
    # Get predictions
    y_pred = model.predict(X_test)
    
    # Calculate SHAP values
    print("\n3. Calculating SHAP values...")
    explainer, shap_values = calculate_shap_values(model, X_train, X_test)
    
    # Generate visualizations
    print("\n4. Creating visualizations...")
    plot_feature_importance(shap_values, X_test, feature_names)
    plot_summary_plot(shap_values, X_test, feature_names)
    
    # Explain individual predictions
    print("\n5. Explaining individual predictions...")
    # Explain a rejected customer
    rejected_idx = np.where(y_pred == 0)[0][0]
    explain_single_prediction(explainer, shap_values, X_test, feature_names,
                             customer_index=rejected_idx, y_test=y_test, y_pred=y_pred)
    
    # Generate report
    print("\n6. Generating explanation report...")
    generate_explanation_report(feature_names, shap_values, X_test, 
                               y_test, y_pred, num_examples=3)
    
    print("\n" + "=" * 60)
    print("✓ ALL EXPLAINABILITY TESTS PASSED!")
    print("=" * 60)
    print("\nCheck the 'outputs/' folder for all visualizations!")