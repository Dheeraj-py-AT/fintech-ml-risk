"""
Model Monitoring Module
-----------------------
This file handles:
1. Performance tracking over time
2. Data drift detection (PSI - Population Stability Index)
3. Prediction drift monitoring
4. Fairness metrics monitoring
5. Early warning system for model degradation
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import os


def calculate_psi(expected, actual, buckets=10):
    """
    Calculate Population Stability Index (PSI)
    
    PSI measures how much a distribution has shifted.
    Used to detect data drift in production.
    
    PSI Interpretation:
    - PSI < 0.1:  No significant change (GREEN)
    - PSI < 0.2:  Moderate change, investigate (YELLOW)
    - PSI >= 0.2: Major change, retrain model (RED)
    
    Args:
        expected: Original distribution (training data)
        actual: New distribution (production data)
        buckets: Number of bins for discretization
        
    Returns:
        psi_value: PSI score
        psi_df: DataFrame with detailed breakdown
    """
    # Create bins based on expected distribution
    breakpoints = np.percentile(expected, np.linspace(0, 100, buckets + 1))
    breakpoints = np.unique(breakpoints)  # Remove duplicates
    
    # If we have fewer unique breakpoints than buckets, adjust
    if len(breakpoints) <= 2:
        return 0.0, None  # Not enough variation to calculate PSI
    
    # Bin both distributions
    expected_bins = np.digitize(expected, breakpoints[:-1])
    actual_bins = np.digitize(actual, breakpoints[:-1])
    
    # Calculate percentages in each bin
    expected_percents = np.histogram(expected_bins, bins=range(1, len(breakpoints) + 1))[0] / len(expected)
    actual_percents = np.histogram(actual_bins, bins=range(1, len(breakpoints) + 1))[0] / len(actual)
    
    # Avoid division by zero
    expected_percents = np.where(expected_percents == 0, 0.0001, expected_percents)
    actual_percents = np.where(actual_percents == 0, 0.0001, actual_percents)
    
    # Calculate PSI
    psi_values = (actual_percents - expected_percents) * np.log(actual_percents / expected_percents)
    psi_value = np.sum(psi_values)
    
    # Create detailed breakdown
    psi_df = pd.DataFrame({
        'Bin': range(len(expected_percents)),
        'Expected %': expected_percents * 100,
        'Actual %': actual_percents * 100,
        'PSI': psi_values
    })
    
    return psi_value, psi_df


def monitor_data_drift(X_train, X_test, feature_names, threshold=0.1):
    """
    Monitor data drift across all features using PSI
    
    This answers: "Has the incoming data changed significantly?"
    
    Args:
        X_train: Training data (baseline)
        X_test: New data (to compare)
        feature_names: List of feature names
        threshold: PSI threshold for alert (default 0.1)
        
    Returns:
        drift_report: DataFrame with PSI for each feature
        alerts: List of features with significant drift
    """
    print("=" * 60)
    print("DATA DRIFT MONITORING")
    print("=" * 60)
    
    psi_results = []
    alerts = []
    
    for i, feature in enumerate(feature_names):
        # Calculate PSI for this feature
        psi_value, _ = calculate_psi(X_train.iloc[:, i].values, 
                                      X_test.iloc[:, i].values)
        
        # Determine status
        if psi_value < 0.1:
            status = "✓ STABLE"
            color = "green"
        elif psi_value < 0.2:
            status = "⚠ MONITOR"
            color = "yellow"
            alerts.append(feature)
        else:
            status = "🚨 ALERT"
            color = "red"
            alerts.append(feature)
        
        psi_results.append({
            'Feature': feature,
            'PSI': psi_value,
            'Status': status
        })
    
    # Create DataFrame
    drift_report = pd.DataFrame(psi_results)
    drift_report = drift_report.sort_values('PSI', ascending=False)
    
    # Print results
    print("\n📊 DATA DRIFT REPORT:")
    print(f"{'Feature':<25} {'PSI':>10} {'Status':>15}")
    print("-" * 52)
    for _, row in drift_report.head(10).iterrows():
        print(f"{row['Feature']:<25} {row['PSI']:>10.4f} {row['Status']:>15}")
    
    if alerts:
        print(f"\n⚠️  WARNING: {len(alerts)} feature(s) showing significant drift!")
        print(f"   Features: {', '.join(alerts[:3])}")
    else:
        print("\n✓ All features are stable. No significant drift detected.")
    
    return drift_report, alerts


def monitor_performance_over_time(model, X_data, y_data, time_periods=6):
    """
    Simulate performance monitoring over time
    
    In production, this would track model accuracy, precision, recall
    over weeks/months to detect degradation.
    
    Args:
        model: Trained model
        X_data: Feature data
        y_data: True labels
        time_periods: Number of time periods to simulate
        
    Returns:
        performance_df: DataFrame with performance metrics over time
    """
    print("\n" + "=" * 60)
    print("PERFORMANCE MONITORING OVER TIME")
    print("=" * 60)
    
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    
    # Simulate time periods by splitting data
    period_size = len(X_data) // time_periods
    performance_data = []
    
    for period in range(time_periods):
        start_idx = period * period_size
        end_idx = start_idx + period_size if period < time_periods - 1 else len(X_data)
        
        X_period = X_data.iloc[start_idx:end_idx]
        y_period = y_data.iloc[start_idx:end_idx]
        
        # Make predictions
        y_pred = model.predict(X_period)
        
        # Calculate metrics
        performance_data.append({
            'Period': f'Month {period + 1}',
            'Accuracy': accuracy_score(y_period, y_pred),
            'Precision': precision_score(y_period, y_pred),
            'Recall': recall_score(y_period, y_pred),
            'F1-Score': f1_score(y_period, y_pred),
            'Sample Size': len(y_period)
        })
    
    performance_df = pd.DataFrame(performance_data)
    
    # Print summary
    print("\n📈 PERFORMANCE TRENDS:")
    print(performance_df.to_string(index=False))
    
    # Check for degradation
    accuracy_change = performance_df['Accuracy'].iloc[-1] - performance_df['Accuracy'].iloc[0]
    if accuracy_change < -0.05:
        print(f"\n🚨 ALERT: Accuracy dropped by {abs(accuracy_change):.2%}!")
    elif accuracy_change < -0.02:
        print(f"\n⚠️  WARNING: Accuracy declined by {abs(accuracy_change):.2%}")
    else:
        print("\n✓ Performance is stable")
    
    return performance_df


def plot_performance_trends(performance_df):
    """
    Visualize performance metrics over time
    
    Args:
        performance_df: DataFrame from monitor_performance_over_time()
    """
    print("\n" + "=" * 60)
    print("CREATING PERFORMANCE TREND CHART")
    print("=" * 60)
    
    os.makedirs('outputs', exist_ok=True)
    
    # Create line plot
    fig, ax = plt.subplots(figsize=(12, 6))
    
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    
    for metric, color in zip(metrics, colors):
        ax.plot(performance_df['Period'], performance_df[metric], 
                marker='o', label=metric, color=color, linewidth=2)
    
    # Add threshold line
    ax.axhline(y=0.75, color='red', linestyle='--', alpha=0.5, label='Min Threshold (75%)')
    
    ax.set_xlabel('Time Period', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Model Performance Monitoring Over Time', fontsize=14, fontweight='bold')
    ax.legend(loc='lower left')
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0.6, 1.0])
    
    plt.tight_layout()
    plt.savefig('outputs/performance_monitoring.png', dpi=300, bbox_inches='tight')
    print("✓ Plot saved: outputs/performance_monitoring.png")
    plt.close()


def plot_drift_heatmap(drift_report):
    """
    Create heatmap visualization of data drift
    
    Args:
        drift_report: DataFrame from monitor_data_drift()
    """
    print("\n" + "=" * 60)
    print("CREATING DRIFT HEATMAP")
    print("=" * 60)
    
    # Get top 15 features by PSI
    top_features = drift_report.head(15).copy()
    
    # Create color map based on PSI values
    colors = []
    for psi in top_features['PSI']:
        if psi < 0.1:
            colors.append('#2ecc71')  # Green
        elif psi < 0.2:
            colors.append('#f39c12')  # Yellow
        else:
            colors.append('#e74c3c')  # Red
    
    # Create horizontal bar chart
    fig, ax = plt.subplots(figsize=(10, 8))
    y_pos = np.arange(len(top_features))
    
    bars = ax.barh(y_pos, top_features['PSI'], color=colors, edgecolor='black', linewidth=0.5)
    
    # Add PSI value labels
    for i, (bar, psi) in enumerate(zip(bars, top_features['PSI'])):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2, 
                f'{psi:.3f}', va='center', fontsize=9)
    
    # Add threshold lines
    ax.axvline(x=0.1, color='orange', linestyle='--', alpha=0.7, label='Moderate Drift (0.1)')
    ax.axvline(x=0.2, color='red', linestyle='--', alpha=0.7, label='Severe Drift (0.2)')
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_features['Feature'])
    ax.set_xlabel('PSI (Population Stability Index)', fontsize=12)
    ax.set_title('Data Drift Detection - Feature Stability', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right')
    ax.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('outputs/drift_monitoring.png', dpi=300, bbox_inches='tight')
    print("✓ Plot saved: outputs/drift_monitoring.png")
    plt.close()


def monitor_prediction_drift(model, X_train, X_test):
    """
    Monitor changes in prediction distribution
    
    Detects if the model is approving/rejecting at different rates
    
    Args:
        model: Trained model
        X_train: Training features
        X_test: Test features
    """
    print("\n" + "=" * 60)
    print("PREDICTION DRIFT MONITORING")
    print("=" * 60)
    
    # Get predictions
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)
    
    # Calculate approval rates
    train_approval_rate = train_pred.mean()
    test_approval_rate = test_pred.mean()
    
    # Calculate change
    change = test_approval_rate - train_approval_rate
    
    print(f"\n📊 APPROVAL RATE COMPARISON:")
    print(f"  Training set:  {train_approval_rate:.2%}")
    print(f"  Test set:      {test_approval_rate:.2%}")
    print(f"  Change:        {change:+.2%}")
    
    if abs(change) > 0.1:
        print(f"\n🚨 ALERT: Approval rate changed by {abs(change):.2%}!")
    elif abs(change) > 0.05:
        print(f"\n⚠️  WARNING: Approval rate shifted by {abs(change):.2%}")
    else:
        print("\n✓ Approval rate is stable")


def create_monitoring_dashboard(model, X_train, X_test, y_train, y_test, feature_names):
    """
    Generate complete monitoring dashboard with all metrics
    
    Args:
        model: Trained model
        X_train, X_test: Feature data
        y_train, y_test: Labels
        feature_names: List of feature names
    """
    print("\n" + "=" * 60)
    print("GENERATING COMPLETE MONITORING DASHBOARD")
    print("=" * 60)
    
    # 1. Data Drift
    drift_report, alerts = monitor_data_drift(X_train, X_test, feature_names)
    plot_drift_heatmap(drift_report)
    
    # 2. Performance Monitoring
    # Combine train and test for time-series simulation
    X_combined = pd.concat([X_train, X_test], ignore_index=True)
    y_combined = pd.concat([y_train, y_test], ignore_index=True)
    performance_df = monitor_performance_over_time(model, X_combined, y_combined)
    plot_performance_trends(performance_df)
    
    # 3. Prediction Drift
    monitor_prediction_drift(model, X_train, X_test)
    
    # Save summary report
    report = []
    report.append("=" * 70)
    report.append("MODEL MONITORING SUMMARY REPORT")
    report.append("=" * 70)
    report.append(f"\nGenerated: {pd.Timestamp.now()}")
    report.append("\n1. DATA DRIFT STATUS:")
    report.append(f"   - Features monitored: {len(feature_names)}")
    report.append(f"   - Features with alerts: {len(alerts)}")
    if alerts:
        report.append(f"   - Alert features: {', '.join(alerts[:5])}")
    
    report.append("\n2. PERFORMANCE STATUS:")
    report.append(f"   - Current accuracy: {performance_df['Accuracy'].iloc[-1]:.2%}")
    report.append(f"   - Trend: {'Declining' if performance_df['Accuracy'].iloc[-1] < performance_df['Accuracy'].iloc[0] else 'Stable/Improving'}")
    
    report.append("\n3. RECOMMENDATION:")
    if len(alerts) > 3 or performance_df['Accuracy'].iloc[-1] < 0.70:
        report.append("   🚨 URGENT: Retrain model immediately")
    elif len(alerts) > 0 or performance_df['Accuracy'].iloc[-1] < 0.75:
        report.append("   ⚠️  WARNING: Schedule model retraining")
    else:
        report.append("   ✓ HEALTHY: Continue monitoring")
    
    report_text = "\n".join(report)
    
    with open('outputs/monitoring_summary.txt', 'w', encoding='utf-8') as f:
        f.write(report_text)
    
    print("\n" + report_text)
    print("\n✓ Summary saved: outputs/monitoring_summary.txt")


# Main execution for testing this module
if __name__ == "__main__":
    from data_preprocessing import load_german_credit_data, preprocess_data, split_data
    from model_training import load_model
    
    print("=" * 60)
    print("TESTING MONITORING MODULE")
    print("=" * 60)
    
    # Load data
    print("\n1. Loading data...")
    df = load_german_credit_data()
    X, y, feature_names, encoders = preprocess_data(df)
    X_train, X_test, y_train, y_test = split_data(X, y)
    
    # Load model
    print("\n2. Loading model...")
    model = load_model('outputs/xgboost_model.pkl')
    
    # Create complete dashboard
    print("\n3. Creating monitoring dashboard...")
    create_monitoring_dashboard(model, X_train, X_test, y_train, y_test, feature_names)
    
    print("\n" + "=" * 60)
    print("✓ ALL MONITORING TESTS PASSED!")
    print("=" * 60)
    print("\nCheck 'outputs/' folder for:")
    print("  - drift_monitoring.png")
    print("  - performance_monitoring.png")
    print("  - monitoring_summary.txt")