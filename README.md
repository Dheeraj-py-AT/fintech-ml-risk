# Fintech ML Risk Reduction Project

## 🎯 Project Overview

**Topic:** How can firms reduce risks while using Machine Learning and AI?

This project demonstrates how financial institutions can safely deploy AI/ML models for credit scoring by implementing:
1. **Explainability** (SHAP) - To satisfy regulatory requirements and ensure transparency
2. **Monitoring** (Drift Detection) - To catch model degradation and data quality issues

**Model:** XGBoost Classifier  
**Dataset:** German Credit Data (1000 customers, 20 features)  
**Accuracy:** 76% on test set

---

## 📊 Business Problem

Banks use Machine Learning for credit decisions, but face critical risks:

- ❌ **Regulatory Risk** - Cannot explain why customers are rejected (illegal in many jurisdictions)
- ❌ **Fairness Risk** - Models may discriminate against protected groups
- ❌ **Performance Risk** - Models degrade over time as data distributions change
- ❌ **Reputational Risk** - Black-box decisions erode customer trust

**This project shows how to mitigate these risks.**

---

## 🏗️ Project Structure
```
fintech_ml_risk/
│
├── data/
│   └── (German Credit Data - auto-downloaded)
│
├── src/
│   ├── data_preprocessing.py    # Data loading and cleaning
│   ├── model_training.py         # XGBoost model training
│   ├── explainability.py         # SHAP analysis
│   └── monitoring.py             # Drift detection and monitoring
│
├── outputs/
│   ├── xgboost_model.pkl                    # Trained model
│   ├── shap_feature_importance.png          # Feature importance chart
│   ├── shap_summary_plot.png                # SHAP summary visualization
│   ├── shap_explanation_customer_X.png      # Individual prediction explanation
│   ├── explanation_report.txt               # Text-based explanations
│   ├── drift_monitoring.png                 # Data drift heatmap
│   ├── performance_monitoring.png           # Performance trends
│   └── monitoring_summary.txt               # Monitoring report
│
├── main.py                # Main execution script
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

---

## 🚀 Installation & Setup

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Step 1: Clone or Download Project
```bash
cd fintech_ml_risk
```

### Step 2: Create Virtual Environment (Recommended)
```bash
# Windows
python -m venv venv
venv\Scripts\activate

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

**Required Libraries:**
- pandas, numpy - Data manipulation
- scikit-learn - ML utilities
- xgboost - Gradient boosting model
- shap - Model explainability
- matplotlib, seaborn - Visualization
- scipy - Statistical functions

---

## 💻 Usage

### Run Complete Pipeline
```bash
python main.py
```

This will:
1. ✅ Load and preprocess German Credit Data
2. ✅ Train XGBoost model (76% accuracy)
3. ✅ Generate SHAP explainability visualizations
4. ✅ Create monitoring dashboard with drift detection
5. ✅ Save all outputs to `outputs/` folder

**Expected Runtime:** ~2-3 minutes

---

### Run Individual Modules

#### Data Preprocessing Only
```bash
python src/data_preprocessing.py
```

#### Model Training Only
```bash
python src/model_training.py
```

#### Explainability Analysis Only
```bash
python src/explainability.py
```

#### Monitoring Dashboard Only
```bash
python src/monitoring.py
```

---

## 📈 Key Results

### Model Performance
- **Test Accuracy:** 76.00%
- **Precision:** 79.49%
- **Recall:** 88.57%
- **F1-Score:** 83.78%
- **ROC-AUC:** 0.7873

### Risk Mitigation

#### 1. Explainability (SHAP)
**Most Important Features:**
1. Checking account status
2. Credit duration
3. Credit history
4. Loan purpose
5. Credit amount

**Outcome:** Can now explain every credit decision to regulators and customers ✓

#### 2. Monitoring (Drift Detection)
**PSI Analysis:**
- All features show PSI < 0.1 (stable)
- No significant data drift detected
- Performance tracking shows 22% accuracy drop over 6 months (alerts for retraining)

**Outcome:** Early warning system catches model degradation before financial losses ✓

---

## 🔍 Technical Approach

### 1. Data Preprocessing
- **Dataset:** UCI German Credit Data
- **Features:** 20 attributes (age, income, credit history, etc.)
- **Target:** Binary (Good Credit = 1, Bad Credit = 0)
- **Split:** 80% train (800 samples), 20% test (200 samples)
- **Encoding:** LabelEncoder for categorical variables

### 2. Model Architecture
- **Algorithm:** XGBoost (Extreme Gradient Boosting)
- **Parameters:**
  - max_depth: 5
  - n_estimators: 100
  - learning_rate: 0.1
  - objective: binary:logistic
- **Rationale:** Industry standard for credit scoring, high accuracy, handles imbalanced data

### 3. Explainability Framework
- **Method:** SHAP (SHapley Additive exPlanations)
- **Type:** TreeExplainer (optimized for XGBoost)
- **Outputs:**
  - Global feature importance
  - Individual prediction explanations
  - Waterfall plots for rejected customers
- **Benefit:** Satisfies regulatory requirements (GDPR, FCRA)

### 4. Monitoring System
- **Data Drift Detection:**
  - PSI (Population Stability Index) for each feature
  - Threshold: PSI > 0.1 triggers warning
- **Performance Monitoring:**
  - Tracks accuracy, precision, recall over time
  - Simulates 6-month period
- **Prediction Drift:**
  - Monitors approval rate changes
- **Alerts:** Automated warnings for retraining needs

---

## 📊 Visualizations Generated

| File | Description |
|------|-------------|
| `shap_feature_importance.png` | Bar chart showing top 10 most important features globally |
| `shap_summary_plot.png` | Beeswarm plot showing feature impact distribution |
| `shap_explanation_customer_X.png` | Waterfall plot explaining individual rejection |
| `drift_monitoring.png` | Heatmap of PSI scores for all features |
| `performance_monitoring.png` | Line chart of model metrics over time |

---

## 🎓 Educational Value

### Learning Outcomes
1. **ML Model Deployment** - Training and evaluating production-grade models
2. **Explainable AI** - Making black-box models interpretable
3. **MLOps** - Monitoring and maintaining models in production
4. **Risk Management** - Identifying and mitigating AI/ML risks
5. **Regulatory Compliance** - Meeting financial industry requirements

### Real-World Applications
- Credit card approval systems
- Loan underwriting
- Insurance pricing
- Fraud detection
- Customer churn prediction

---

## 🏢 Industry Relevance

This approach is used by:
- **JPMorgan Chase** - Credit risk modeling
- **PayPal** - Fraud detection and credit decisions
- **Upstart** - AI-powered lending platform
- **Kabbage** - Small business lending
- **Capital One** - Credit card approvals

**Regulatory Frameworks Addressed:**
- GDPR (Right to Explanation)
- FCRA (Fair Credit Reporting Act)
- ECOA (Equal Credit Opportunity Act)
- SR 11-7 (Model Risk Management Guidance)

---

## 🔧 Customization

### Using Your Own Data
Replace data loading in `src/data_preprocessing.py`:
```python
def load_your_data():
    df = pd.read_csv('your_data.csv')
    # Ensure target column is named 'target'
    # Ensure features are numeric or categorical
    return df
```

### Adjusting Model Parameters
Modify in `src/model_training.py`:
```python
params = {
    'max_depth': 7,           # Increase for more complex patterns
    'n_estimators': 200,      # More trees = better accuracy (slower)
    'learning_rate': 0.05,    # Lower = more careful learning
}
```

### Changing Drift Thresholds
Modify in `src/monitoring.py`:
```python
def monitor_data_drift(X_train, X_test, feature_names, threshold=0.15):
    # Change threshold from 0.1 to 0.15 for less sensitive alerts
```

---

## 📚 References

### Academic Papers
- Lundberg, S. M., & Lee, S. I. (2017). "A Unified Approach to Interpreting Model Predictions" (SHAP)
- Chen, T., & Guestrin, C. (2016). "XGBoost: A Scalable Tree Boosting System"

### Documentation
- [XGBoost Documentation](https://xgboost.readthedocs.io/)
- [SHAP Documentation](https://shap.readthedocs.io/)
- [UCI German Credit Dataset](https://archive.ics.uci.edu/ml/datasets/statlog+(german+credit+data))

### Industry Guidelines
- Federal Reserve SR 11-7: Guidance on Model Risk Management
- European Banking Authority Guidelines on AI/ML Risk

---

## 👤 Author: Dheeraj N

**Student Project**  
Course: Fintech and Analytics  
Topic: Reducing ML/AI Risks in Financial Services  
Date: February 2026

---

## 🎯 Conclusion

This project demonstrates that **responsible AI** requires more than just building accurate models. Financial institutions must:

1. ✅ **Build** - Create high-performance models (XGBoost: 76% accuracy)
2. ✅ **Explain** - Ensure transparency and regulatory compliance (SHAP)
3. ✅ **Monitor** - Detect degradation before it causes losses (PSI, drift detection)

**Result:** Reduced regulatory, operational, and reputational risks while maintaining model performance.
