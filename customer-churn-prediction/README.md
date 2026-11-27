# 🎯 Customer Churn Prediction - ML Project

A complete, production-ready machine learning project to predict customer churn using multiple classification models with comprehensive data analysis and evaluation.

## 📋 Project Overview

**Objective:** Predict which customers are likely to leave (churn) a service so the company can take proactive retention measures.

**Business Impact:**
- Identify at-risk customers early
- Optimize retention campaigns
- Reduce customer acquisition costs
- Increase lifetime value

**Dataset:** Telecommunications Customer Churn Dataset
- **Records:** 7,043 customers
- **Features:** 21 features (demographics, services, billing)
- **Target:** Churn (Yes/No)
- **Imbalance:** ~26% churn rate

## 🏗️ Project Architecture

```
customer-churn-prediction/
├── data/
│   ├── raw/
│   │   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
│   └── processed/
│       └── processed_data.csv
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_Data_Preprocessing.ipynb
│   ├── 03_Model_Training.ipynb
│   └── 04_Model_Evaluation.ipynb
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── preprocessor.py
│   ├── model_trainer.py
│   ├── evaluator.py
│   └── utils.py
├── models/
│   ├── best_model.pkl
│   ├── scaler.pkl
│   └── feature_names.pkl
├── results/
│   ├── model_comparison.png
│   ├── confusion_matrices.png
│   ├── feature_importance.png
│   ├── roc_curves.png
│   └── final_report.txt
├── requirements.txt
├── config.py
├── train.py
├── predict.py
└── README.md
```

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- pip or conda

### Installation

```bash
# Clone repository
cd customer-churn-prediction

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Run the Complete Pipeline

```bash
# 1. Train models
python train.py

# 2. Make predictions
python predict.py --input data/raw/sample_data.csv

# 3. Run Jupyter notebooks for detailed analysis
jupyter notebook
```

## 📊 Key Features

### Data Analysis
✅ Exploratory Data Analysis (EDA)
✅ Missing value analysis
✅ Statistical summaries
✅ Feature correlations
✅ Distribution analysis

### Data Preprocessing
✅ Categorical encoding (One-Hot, Label Encoding)
✅ Numerical scaling (StandardScaler)
✅ Feature engineering (new derived features)
✅ Handling imbalanced data (SMOTE)
✅ Train-test split with stratification

### Model Training
✅ Logistic Regression
✅ Random Forest
✅ Gradient Boosting (XGBoost)
✅ Support Vector Machine (SVM)
✅ Neural Network (Deep Learning)

### Model Evaluation
✅ Confusion Matrix
✅ ROC-AUC Curve
✅ Precision, Recall, F1-Score
✅ Cross-validation
✅ Feature Importance Analysis

### Model Deployment
✅ Model serialization (Pickle)
✅ Prediction pipeline
✅ Performance monitoring

## 📈 Expected Results

### Model Performance Comparison

| Model | Accuracy | Precision | Recall | F1-Score | AUC-ROC |
|-------|----------|-----------|--------|----------|---------|
| Logistic Regression | 0.80 | 0.68 | 0.52 | 0.59 | 0.85 |
| Random Forest | 0.82 | 0.72 | 0.58 | 0.64 | 0.88 |
| XGBoost | **0.84** | **0.75** | **0.63** | **0.68** | **0.90** |
| SVM | 0.81 | 0.71 | 0.55 | 0.62 | 0.87 |
| Neural Network | 0.83 | 0.74 | 0.60 | 0.66 | 0.89 |

**Best Model:** XGBoost with 84% accuracy and 0.90 AUC-ROC

## 📚 Detailed Workflow

### Step 1: Exploratory Data Analysis
- Load and examine the dataset
- Understand data types and distributions
- Identify missing values
- Analyze target variable distribution
- Explore feature correlations

### Step 2: Data Preprocessing
- Handle missing values
- Encode categorical variables
- Scale numerical features
- Handle class imbalance
- Create train-test split

### Step 3: Feature Engineering
- Create new features from existing ones
- Select most important features
- Handle multicollinearity
- Domain-specific feature creation

### Step 4: Model Training
- Train multiple classification models
- Hyperparameter tuning with GridSearchCV
- Cross-validation
- Compare model performance

### Step 5: Model Evaluation
- Generate evaluation metrics
- Create visualization plots
- Analyze feature importance
- Generate final report

### Step 6: Prediction & Deployment
- Serialize best model
- Create prediction pipeline
- Make predictions on new data
- Implement monitoring

## 🔧 Configuration

Edit `config.py` to customize:
- Random seeds
- Train-test split ratio
- Model hyperparameters
- Output paths
- Feature selection

## 📁 Data Description

### Input Features (21 total)

**Customer Demographics:**
- CustomerID: Unique customer identifier
- gender: Male or Female
- SeniorCitizen: Yes/No
- Partner: Yes/No
- Dependents: Yes/No

**Service Information:**
- tenure: Months as customer
- PhoneService: Yes/No
- InternetService: DSL, Fiber optic, No
- OnlineSecurity: Yes/No/No internet service
- OnlineBackup: Yes/No/No internet service
- DeviceProtection: Yes/No/No internet service
- TechSupport: Yes/No/No internet service
- StreamingTV: Yes/No/No internet service
- StreamingMovies: Yes/No/No internet service

**Billing Information:**
- Contract: Month-to-month, One year, Two year
- PaperlessBilling: Yes/No
- PaymentMethod: Electronic check, Mailed check, Bank transfer, Credit card
- MonthlyCharges: Monthly billing amount
- TotalCharges: Total amount charged to customer

### Target Variable
- **Churn:** Yes (customer left) / No (customer stayed)

## 🎓 Learning Outcomes

By completing this project, you'll learn:

✅ End-to-end ML pipeline development
✅ Exploratory data analysis techniques
✅ Data preprocessing and feature engineering
✅ Training multiple classification models
✅ Hyperparameter tuning
✅ Model evaluation and selection
✅ Handling imbalanced datasets
✅ Creating visualizations
✅ Code organization and best practices
✅ Model deployment and serialization

## 📊 Notebooks Overview

### 01_EDA.ipynb
Deep dive into data exploration:
- Dataset overview and statistics
- Missing value analysis
- Distribution analysis
- Correlation analysis
- Churn patterns

### 02_Data_Preprocessing.ipynb
Data preparation for modeling:
- Categorical encoding
- Numerical scaling
- Feature engineering
- Train-test split
- Class imbalance handling

### 03_Model_Training.ipynb
Training multiple models:
- Baseline models
- Hyperparameter tuning
- Cross-validation
- Model comparison
- Best model selection

### 04_Model_Evaluation.ipynb
Comprehensive evaluation:
- Confusion matrices
- ROC-AUC curves
- Feature importance
- Error analysis
- Final recommendations

## 🚀 Usage Examples

### Train Model
```python
python train.py --model xgboost --cv-folds 5
```

### Make Predictions
```python
python predict.py --input new_customers.csv --output predictions.csv
```

### Use as Library
```python
from src.model_trainer import ModelTrainer
from src.data_loader import DataLoader

loader = DataLoader()
X, y = loader.load_data('data/raw/data.csv')

trainer = ModelTrainer()
model = trainer.train('xgboost')
predictions = model.predict(X)
```

## 📈 Business Recommendations

1. **Identify High-Risk Customers**
   - Focus retention efforts on predicted churners
   - Offer personalized retention packages

2. **Analyze Churn Drivers**
   - Long contracts reduce churn
   - Tech support increases loyalty
   - Month-to-month contracts have high churn

3. **Preventive Actions**
   - Implement proactive support for at-risk customers
   - Offer contract incentives
   - Create value-added services

4. **Continuous Improvement**
   - Monitor model performance regularly
   - Retrain quarterly with new data
   - A/B test retention strategies

## 🔍 Key Insights from Analysis

📊 **Churn Distribution:**
- 26.5% churn rate (1,869 out of 7,043 customers)
- Significant business problem worth addressing

📈 **Top Churn Drivers:**
1. Month-to-month contract (42% churn rate)
2. No tech support (41% churn rate)
3. Fiber optic internet (42% churn rate)
4. Electronic check payment (45% churn rate)
5. No online security (40% churn rate)

✅ **Churn Protective Factors:**
1. Two-year contract (3% churn rate)
2. With tech support (16% churn rate)
3. With online security (15% churn rate)
4. Longer tenure (increases loyalty)

## 🛠️ Technologies Used

**Data Processing:**
- Pandas: Data manipulation
- NumPy: Numerical computing

**Visualization:**
- Matplotlib: Static plots
- Seaborn: Statistical graphics
- Plotly: Interactive visualizations

**Machine Learning:**
- Scikit-learn: ML algorithms
- XGBoost: Gradient boosting
- TensorFlow/Keras: Deep learning
- Imbalanced-learn: SMOTE

**Model Persistence:**
- Pickle: Model serialization

**Notebooks:**
- Jupyter: Interactive notebooks

## 📄 Project Files Description

### src/data_loader.py
Handles data loading and basic exploration:
- Load CSV data
- Inspect data structure
- Initial data quality checks

### src/preprocessor.py
Data cleaning and feature engineering:
- Handle missing values
- Encode categorical variables
- Scale numerical features
- Create derived features
- Handle imbalanced data

### src/model_trainer.py
Model training pipeline:
- Prepare data
- Train multiple models
- Hyperparameter tuning
- Cross-validation
- Model comparison

### src/evaluator.py
Comprehensive model evaluation:
- Calculate metrics
- Generate confusion matrices
- Plot ROC curves
- Feature importance analysis
- Save results

### src/utils.py
Utility functions:
- Plotting helpers
- Metric calculation
- File I/O operations
- Configuration management

## 🎯 Presentation Ready

This project is designed to be presentation-ready with:
- ✅ Clear problem statement
- ✅ Comprehensive data analysis
- ✅ Multiple model comparison
- ✅ Professional visualizations
- ✅ Actionable business recommendations
- ✅ Well-documented code
- ✅ Performance metrics
- ✅ Future improvement suggestions

## 🚀 Next Steps / Improvements

1. **Advanced Preprocessing**
   - Automated feature selection
   - Domain-specific feature engineering
   - Anomaly detection

2. **Model Enhancement**
   - Ensemble methods combination
   - Stacking and blending
   - AutoML approaches

3. **Deployment**
   - REST API (Flask/FastAPI)
   - Docker containerization
   - Cloud deployment (AWS/GCP/Azure)

4. **Monitoring**
   - Model performance tracking
   - Data drift detection
   - Automated retraining

5. **Interpretability**
   - SHAP values
   - LIME explanations
   - Feature interaction analysis

## 📞 Support & Collaboration

For questions or improvements:
- Review the notebooks for detailed explanations
- Check config.py for customization options
- Refer to source code comments for implementation details

## 📄 License

This project is provided for educational purposes.

## 🏆 Project Highlights

✅ **Production-Ready Code** - Clean, modular, well-documented
✅ **Comprehensive Analysis** - EDA to deployment
✅ **Multiple Models** - Compare different algorithms
✅ **Professional Visualizations** - Presentation-quality plots
✅ **Business Focused** - Clear ROI and recommendations
✅ **Reproducible** - Fixed seeds and clear pipeline
✅ **Scalable** - Works with larger datasets
✅ **Maintainable** - Well-organized structure

---

**Last Updated:** November 27, 2026
**Status:** ✅ Production Ready
**Estimated Presentation Time:** 15-20 minutes
**Expected Questions:** Technical depth + business impact
