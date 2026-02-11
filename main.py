"""
Main Execution Script
---------------------
Fintech ML Risk Reduction Project
Topic: How can firms reduce risks while using ML and AI?

This script demonstrates:
1. Building an XGBoost credit scoring model
2. Explaining decisions with SHAP (regulatory compliance)
3. Monitoring model for drift and degradation

Run: python main.py
"""

import os
import sys
from datetime import datetime

# Import our modules
from src.data_preprocessing import load_german_credit_data, preprocess_data, split_data
from src.model_training import train_xgboost_model, evaluate_model, save_model
from src.explainability import (calculate_shap_values, plot_feature_importance, 
                                 plot_summary_plot, explain_single_prediction,
                                 generate_explanation_report)
from src.monitoring import create_monitoring_dashboard

import warnings
warnings.filterwarnings('ignore')


def print_header(text):
    """Pretty print section headers"""
    print("\n" + "=" * 70)
    print(f"  {text}")
    print("=" * 70)


def main():
    """
    Main execution function - runs complete pipeline
    """
    print_header("FINTECH ML RISK REDUCTION PROJECT")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("\nTopic: How can firms reduce risks while using ML and AI?")
    print("Model: XGBoost Credit Scoring")
    print("Dataset: German Credit Data (1000 customers)")
    
    # Create outputs directory
    os.makedirs('outputs', exist_ok=True)
    
    # =====================================================================
    # STEP 1: DATA PREPARATION
    # =====================================================================
    print_header("STEP 1: DATA PREPARATION")
    
    print("\n📥 Loading German Credit Data...")
    df = load_german_credit_data()
    
    if df is None:
        print("❌ Failed to load data. Exiting.")
        sys.exit(1)
    
    print("\n🔧 Preprocessing data...")
    X, y, feature_names, encoders = preprocess_data(df)
    
    print("\n✂️  Splitting into train/test sets...")
    X_train, X_test, y_train, y_test = split_data(X, y)
    
    # =====================================================================
    # STEP 2: MODEL TRAINING
    # =====================================================================
    print_header("STEP 2: MODEL TRAINING - XGBoost")
    
    print("\n🤖 Training XGBoost classifier...")
    print("   This is where the RISK begins - powerful but black-box model")
    
    model = train_xgboost_model(X_train, y_train)
    
    print("\n📊 Evaluating model performance...")
    metrics = evaluate_model(model, X_train, y_train, X_test, y_test)
    
    print("\n💾 Saving model...")
    save_model(model, 'outputs/xgboost_model.pkl')
    
    # =====================================================================
    # STEP 3: RISK MITIGATION #1 - EXPLAINABILITY
    # =====================================================================
    print_header("STEP 3: RISK MITIGATION #1 - EXPLAINABILITY (SHAP)")
    
    print("\n🔍 Why Explainability?")
    print("   • Regulatory Compliance: Must explain credit rejections")
    print("   • Fairness: Detect and prevent discrimination")
    print("   • Trust: Customers & stakeholders need transparency")
    print("   • Debugging: Understand model errors")
    
    print("\n🧮 Calculating SHAP values...")
    print("   (This quantifies each feature's contribution to predictions)")
    explainer, shap_values = calculate_shap_values(model, X_train, X_test)
    
    print("\n📊 Creating explainability visualizations...")
    
    # Global feature importance
    plot_feature_importance(shap_values, X_test, feature_names, top_n=10)
    
    # Summary plot
    plot_summary_plot(shap_values, X_test, feature_names)
    
    # Explain specific predictions
    y_pred = model.predict(X_test)
    
    # Find a rejected customer to explain
    import numpy as np
    rejected_customers = np.where(y_pred == 0)[0]
    if len(rejected_customers) > 0:
        rejected_idx = rejected_customers[0]
        print(f"\n💡 Explaining why Customer #{rejected_idx} was REJECTED...")
        explain_single_prediction(explainer, shap_values, X_test, feature_names,
                                 customer_index=rejected_idx, 
                                 y_test=y_test, y_pred=y_pred)
    
    # Generate text report
    print("\n📝 Generating explanation report for rejected customers...")
    generate_explanation_report(feature_names, shap_values, X_test, 
                               y_test, y_pred, num_examples=3)
    
    # =====================================================================
    # STEP 4: RISK MITIGATION #2 - MONITORING
    # =====================================================================
    print_header("STEP 4: RISK MITIGATION #2 - MODEL MONITORING")
    
    print("\n📡 Why Monitoring?")
    print("   • Data Drift: Input data distributions change over time")
    print("   • Concept Drift: Relationships between features & target change")
    print("   • Performance Decay: Model accuracy degrades")
    print("   • Bias Creep: Fairness issues emerge gradually")
    
    print("\n🔬 Running comprehensive monitoring...")
    create_monitoring_dashboard(model, X_train, X_test, y_train, y_test, feature_names)
    
    # =====================================================================
    # FINAL SUMMARY
    # =====================================================================
    print_header("PROJECT COMPLETE - SUMMARY")
    
    print("\n✅ WHAT WE ACCOMPLISHED:")
    print("\n1️⃣  Built XGBoost Model")
    print(f"   • Test Accuracy: {metrics['test']['accuracy']:.2%}")
    print(f"   • ROC-AUC: {metrics['test']['roc_auc']:.4f}")
    print("   ⚠️  Risk: Black-box, hard to explain")
    
    print("\n2️⃣  Added Explainability (SHAP)")
    print("   ✓ Can explain every prediction")
    print("   ✓ Identifies most important features")
    print("   ✓ Satisfies regulatory requirements")
    print("   ✓ Enables bias detection")
    
    print("\n3️⃣  Implemented Monitoring")
    print("   ✓ Tracks data drift (PSI)")
    print("   ✓ Monitors performance over time")
    print("   ✓ Detects approval rate changes")
    print("   ✓ Early warning system")
    
    print("\n📂 OUTPUT FILES GENERATED:")
    print("   • outputs/xgboost_model.pkl - Trained model")
    print("   • outputs/shap_feature_importance.png - Global feature importance")
    print("   • outputs/shap_summary_plot.png - Detailed SHAP analysis")
    print("   • outputs/shap_explanation_customer_X.png - Individual explanation")
    print("   • outputs/explanation_report.txt - Text explanations")
    print("   • outputs/drift_monitoring.png - Data drift heatmap")
    print("   • outputs/performance_monitoring.png - Performance trends")
    print("   • outputs/monitoring_summary.txt - Monitoring report")
    
    print("\n" + "=" * 70)
    print("🎯 CONCLUSION: How firms reduce ML/AI risks")
    print("=" * 70)
    print("\n1. TRANSPARENCY LAYER (Explainability)")
    print("   → Reduces regulatory, legal, and reputational risks")
    
    print("\n2. MONITORING LAYER (Drift Detection)")
    print("   → Reduces operational and performance risks")
    
    print("\n3. GOVERNANCE FRAMEWORK (Both combined)")
    print("   → Creates sustainable, responsible AI deployment")
    
    print("\n" + "=" * 70)
    print(f"✓ Project completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Execution interrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"\n\n❌ Error occurred: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)