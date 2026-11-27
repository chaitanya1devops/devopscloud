# Configuration for Customer Churn Prediction Project

import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / 'data'
RAW_DATA_DIR = DATA_DIR / 'raw'
PROCESSED_DATA_DIR = DATA_DIR / 'processed'
MODELS_DIR = PROJECT_ROOT / 'models'
RESULTS_DIR = PROJECT_ROOT / 'results'
NOTEBOOKS_DIR = PROJECT_ROOT / 'notebooks'

# Create directories if they don't exist
for directory in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, RESULTS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Data configuration
DATA_FILE = RAW_DATA_DIR / 'WA_Fn-UseC_-Telco-Customer-Churn.csv'
PROCESSED_DATA_FILE = PROCESSED_DATA_DIR / 'processed_data.csv'

# Target variable
TARGET_COLUMN = 'Churn'
TARGET_VALUES = {'No': 0, 'Yes': 1}

# Train-test split
TEST_SIZE = 0.2
VALIDATION_SIZE = 0.2
RANDOM_SEED = 42

# Model training
CV_FOLDS = 5
SCORING_METRIC = 'roc_auc'
IMBALANCE_SAMPLING_METHOD = 'smote'  # Options: 'smote', 'random_over', 'random_under'

# Features to drop
FEATURES_TO_DROP = ['customerID']

# Categorical features (will be encoded)
CATEGORICAL_FEATURES = [
    'gender',
    'SeniorCitizen',
    'Partner',
    'Dependents',
    'PhoneService',
    'InternetService',
    'OnlineSecurity',
    'OnlineBackup',
    'DeviceProtection',
    'TechSupport',
    'StreamingTV',
    'StreamingMovies',
    'Contract',
    'PaperlessBilling',
    'PaymentMethod'
]

# Binary features (Yes/No)
BINARY_FEATURES = [
    'gender',
    'SeniorCitizen',
    'Partner',
    'Dependents',
    'PhoneService',
    'PaperlessBilling'
]

# Numerical features
NUMERICAL_FEATURES = [
    'tenure',
    'MonthlyCharges',
    'TotalCharges'
]

# Model hyperparameters
MODEL_PARAMS = {
    'logistic_regression': {
        'C': [0.001, 0.01, 0.1, 1, 10],
        'max_iter': [1000],
        'solver': ['lbfgs', 'liblinear']
    },
    'random_forest': {
        'n_estimators': [50, 100, 200],
        'max_depth': [10, 20, 30, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    },
    'xgboost': {
        'n_estimators': [100, 200, 300],
        'learning_rate': [0.01, 0.05, 0.1],
        'max_depth': [3, 5, 7],
        'subsample': [0.7, 0.8, 0.9],
        'colsample_bytree': [0.7, 0.8, 0.9]
    },
    'svm': {
        'C': [0.1, 1, 10],
        'kernel': ['linear', 'rbf'],
        'gamma': ['scale', 'auto']
    }
}

# Output configuration
SAVE_PLOTS = True
SAVE_MODELS = True
PLOT_DPI = 300
PLOT_STYLE = 'seaborn-v0_8-darkgrid'

# Logging
LOG_LEVEL = 'INFO'
LOG_FILE = PROJECT_ROOT / 'logs' / 'churn_project.log'

# Display configuration
pd_display_max_rows = 100
pd_display_max_columns = None
pd_display_width = None

# Class weights for imbalanced data
CLASS_WEIGHT = 'balanced'

# Threshold for predictions
PREDICTION_THRESHOLD = 0.5

# API Configuration
API_HOST = '0.0.0.0'
API_PORT = 5000
API_DEBUG = False

print("✓ Configuration loaded successfully")
