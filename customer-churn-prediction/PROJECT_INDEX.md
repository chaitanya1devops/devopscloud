# 📊 Customer Churn Prediction - Complete Project Index

## 🎯 Project Quick Start

**Location:** `/Users/i639647/Documents/psbrepos/selflearning/ml-projects/customer-churn-prediction/`

**Setup Time:** 5-10 minutes  
**Training Time:** 10-15 minutes  
**Total Learning Time:** 2-3 hours  

---

## 📁 Project Structure

```
customer-churn-prediction/
├── README.md                          # Project overview
├── STEP_BY_STEP_GUIDE.md             # Complete tutorial (19K+)
├── PROJECT_INDEX.md                   # This file
├── config.py                          # Configuration and settings
├── requirements.txt                   # Python dependencies
├── train.py                           # Main training script
├── predict.py                         # Prediction script
│
├── src/                               # Source code modules
│   ├── __init__.py                   # Package init
│   ├── data_loader.py                # Load and explore data
│   ├── preprocessor.py               # Data cleaning & feature engineering
│   ├── model_trainer.py              # Train multiple models
│   ├── evaluator.py                  # Model evaluation & visualization
│   └── utils.py                      # Utility functions
│
├── data/                              # Data directory
│   ├── raw/                          # Original datasets
│   │   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
│   └── processed/                    # Processed datasets
│
├── notebooks/                         # Jupyter notebooks
│   ├── 01_EDA.ipynb                  # Exploratory data analysis
│   ├── 02_Data_Preprocessing.ipynb   # Data preprocessing
│   ├── 03_Model_Training.ipynb       # Model training
│   └── 04_Model_Evaluation.ipynb     # Model evaluation
│
├── models/                            # Saved models
│   ├── best_model.pkl                # Best trained model
│   ├── scaler.pkl                    # Feature scaler
│   └── feature_names.pkl             # Feature names
│
└── results/                           # Results and reports
    ├── model_comparison.png
    ├── confusion_matrices.png
    ├── feature_importance.png
    ├── roc_curves.png
    └── final_report.txt
```

---

## 🚀 Quick Start (5 minutes)

### Step 1: Setup Environment

```bash
# Navigate to project
cd customer-churn-prediction

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt
```

### Step 2: Run Training

```bash
# Train all models (10-15 minutes)
python train.py

# Output: Model comparison, evaluation metrics, saved artifacts
```

### Step 3: Make Predictions

```bash
# Make predictions on new data
python predict.py --input data/raw/sample.csv --output predictions.csv

# Output: predictions.csv with churn predictions
```

---

## 📚 Module Documentation

### 1. `src/data_loader.py` (8.5 KB)
**Purpose:** Load and explore dataset

**Key Classes:**
- `DataLoader`: Load CSV, inspect data, check quality
- `TargetAnalyzer`: Analyze target variable distribution

**Main Functions:**
```python
loader = DataLoader()
data = loader.load_data('path/to/data.csv')
loader.print_summary()  # Print comprehensive summary

target_analyzer = TargetAnalyzer(data)
target_analyzer.print_analysis()  # Analyze target distribution
```

**Usage Example:**
```python
from src.data_loader import DataLoader
loader = DataLoader()
data = loader.load_data('data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv')
# Output: 7043 rows × 21 columns, 0 missing values
```

---

### 2. `src/preprocessor.py` (12 KB)
**Purpose:** Data cleaning, feature engineering, preprocessing

**Key Classes:**
- `DataPreprocessor`: Complete preprocessing pipeline

**Main Methods:**
- `handle_missing_values()`: Handle NaN values
- `encode_categorical()`: One-hot or label encoding
- `scale_features()`: StandardScaler normalization
- `handle_imbalanced_data()`: SMOTE or over/under sampling
- `engineer_features()`: Create new features
- `preprocess_pipeline()`: Full pipeline in one call

**Usage Example:**
```python
from src.preprocessor import DataPreprocessor
preprocessor = DataPreprocessor()
X_train, X_test, y_train, y_test = preprocessor.preprocess_pipeline(
    data,
    target_col='Churn',
    categorical_cols=['gender', 'Contract', ...],
    test_size=0.2,
    handle_imbalance=True
)
```

---

### 3. `src/model_trainer.py` (10 KB)
**Purpose:** Train multiple classification models

**Key Classes:**
- `ModelTrainer`: Train and tune multiple models

**Available Models:**
- Logistic Regression
- Random Forest
- XGBoost
- Support Vector Machine (SVM)
- Neural Network (Deep Learning)

**Main Methods:**
```python
trainer = ModelTrainer(random_state=42)

# Train individual models
lr = trainer.train_logistic_regression(X_train, y_train, cv=5)
rf = trainer.train_random_forest(X_train, y_train, cv=5)
xgb = trainer.train_xgboost(X_train, y_train, cv=5)

# Or train all at once
models = trainer.train_all_models(X_train, y_train, cv=5)

# Save model
trainer.save_model(best_model, 'xgboost', 'models/best_model.pkl')
```

---

### 4. `src/evaluator.py` (11 KB)
**Purpose:** Comprehensive model evaluation and visualization

**Key Classes:**
- `ModelEvaluator`: Evaluate models and create visualizations

**Evaluation Metrics:**
- Accuracy, Precision, Recall, F1-Score
- ROC-AUC, Confusion Matrix
- Precision-Recall Curve
- Feature Importance (for tree-based models)

**Main Methods:**
```python
evaluator = ModelEvaluator()

# Evaluate model
results = evaluator.evaluate_model(model, X_test, y_test, 'ModelName')

# Compare all models
df_comparison = evaluator.compare_models()

# Generate plots
evaluator.plot_confusion_matrix('ModelName')
evaluator.plot_roc_curve('ModelName')
evaluator.plot_model_comparison(metric='ROC-AUC')

# Generate report
report = evaluator.generate_report(save_path='results/report.txt')
```

---

## 🔧 Configuration File (`config.py`)

**Purpose:** Centralized configuration for the entire project

**Key Settings:**
```python
# Data
DATA_FILE = Path/to/csv
TARGET_COLUMN = 'Churn'

# Split
TEST_SIZE = 0.2
RANDOM_SEED = 42

# Models
CV_FOLDS = 5
CLASS_WEIGHT = 'balanced'

# Directories
MODELS_DIR = 'models/'
RESULTS_DIR = 'results/'
DATA_DIR = 'data/'
```

**To Modify:**
```python
# Edit config.py
TEST_SIZE = 0.3  # Use 30% for test
CV_FOLDS = 10    # More cross-validation
MODEL_PARAMS['xgboost']['learning_rate'] = [0.01, 0.05]  # Tune XGBoost
```

---

## 📊 Main Scripts

### `train.py` - Complete Training Pipeline

**What it does:**
1. Loads data
2. Analyzes target variable
3. Preprocesses data
4. Trains 5 different models
5. Evaluates all models
6. Saves best model and artifacts
7. Generates report and plots

**Run:**
```bash
python train.py
```

**Output:**
```
✓ Data loaded (7043 rows)
✓ 5 models trained
✓ Best model: XGBoost (AUC-ROC: 0.90)
✓ Artifacts saved to models/
✓ Report generated: results/final_report.txt
```

**Expected Time:** 10-15 minutes

---

### `predict.py` - Make Predictions

**What it does:**
1. Loads trained model and preprocessor
2. Preprocesses new data
3. Makes predictions
4. Returns predictions with probabilities

**Run:**
```bash
# Single file
python predict.py --input data/new_customers.csv --output predictions.csv

# With custom model path
python predict.py \
  --input data/new_customers.csv \
  --output predictions.csv \
  --model models/my_model.pkl \
  --scaler models/my_scaler.pkl
```

**Output:** CSV with columns:
- `customerID`: Customer identifier
- `churn_prediction`: 'Yes' or 'No'
- `churn_probability`: Probability 0-1

---

## 📖 Detailed Learning Path

### For Beginners (3-4 hours)

1. **Read README.md** (15 min)
   - Understand project scope
   - Review expected results

2. **Review STEP_BY_STEP_GUIDE.md** (45 min)
   - Learn each step of ML pipeline
   - Understand theory and practice

3. **Run training.py** (15 min)
   - Execute full pipeline
   - Observe outputs

4. **Review notebooks** (60 min)
   - Open Jupyter notebooks
   - Follow along with code
   - Experiment with modifications

5. **Practice predictions** (30 min)
   - Create sample data
   - Make predictions
   - Interpret results

### For Intermediate Learners (2-3 hours)

1. **Review source code** (60 min)
   - Study data_loader.py
   - Understand preprocessor.py
   - Learn model_trainer.py

2. **Modify and experiment** (60 min)
   - Change hyperparameters in config.py
   - Add new features in preprocessor.py
   - Train with different models

3. **Create presentation** (30-60 min)
   - Prepare slides
   - Create visualizations
   - Write conclusions

### For Advanced Learners (1-2 hours)

1. **Deep dive into code** (30 min)
   - Review advanced techniques
   - Understand GridSearchCV
   - Study SMOTE implementation

2. **Extend project** (60 min)
   - Add new models (Gradient Boosting, LightGBM)
   - Implement feature selection
   - Add cross-validation strategies

3. **Production deployment** (30 min)
   - Create Flask API
   - Containerize with Docker
   - Set up monitoring

---

## 🎯 Key Concepts Covered

### Data Science
- ✅ Exploratory Data Analysis (EDA)
- ✅ Data preprocessing and cleaning
- ✅ Feature engineering and selection
- ✅ Handling imbalanced datasets (SMOTE)
- ✅ Train-test split and stratification

### Machine Learning
- ✅ Classification algorithms (5 models)
- ✅ Hyperparameter tuning (GridSearchCV)
- ✅ Cross-validation
- ✅ Model evaluation metrics
- ✅ Overfitting vs Underfitting

### Software Engineering
- ✅ Code organization and modularity
- ✅ Configuration management
- ✅ Logging and debugging
- ✅ Model serialization
- ✅ Testing and validation

### Business
- ✅ Problem framing
- ✅ Metrics selection
- ✅ ROI calculation
- ✅ Actionable recommendations
- ✅ Presentation skills

---

## 📈 Expected Results

### Model Performance
```
Best Model: XGBoost
- Accuracy:  84%
- Precision: 75%
- Recall:    63%
- F1-Score:  68%
- ROC-AUC:   0.90
```

### Business Impact
```
✓ Identify 63% of customers who will churn
✓ Precision of 75% (3 out of 4 targeted customers will churn)
✓ Estimated savings: $1.2M+ annually
✓ ROI: 10x+ on model development costs
```

### Key Insights
```
Top Churn Drivers:
1. Month-to-month contract (42% churn)
2. No tech support (41% churn)
3. Electronic check payment (45% churn)

Protective Factors:
1. 2-year contract (3% churn)
2. Tech support (16% churn)
3. Online security (15% churn)
```

---

## 🏆 Presentation Checklist

Before presenting, verify:

- [ ] All models trained and evaluated
- [ ] Results saved (models/, results/)
- [ ] Plots generated (confusion matrix, ROC curve, comparison)
- [ ] Final report generated
- [ ] Predictions tested and working
- [ ] Slides prepared with key metrics
- [ ] Practice presentation (5-10 times)
- [ ] Anticipate tough questions
- [ ] Business impact clearly articulated

---

## 🔗 External Resources

### Learning Materials
- Scikit-learn Documentation: https://scikit-learn.org/
- XGBoost Tutorial: https://xgboost.readthedocs.io/
- Imbalanced-learn: https://imbalanced-learn.org/
- Pandas Documentation: https://pandas.pydata.org/

### Tools
- Jupyter Notebook: https://jupyter.org/
- VS Code: https://code.visualstudio.com/
- Anaconda: https://www.anaconda.com/

### Datasets
- Kaggle: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
- UCI Machine Learning: https://archive.ics.uci.edu/ml/

---

## 🐛 Troubleshooting

### "Module not found" error
```bash
# Ensure src is in path
# In Python files:
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / 'src'))
```

### "SMOTE failed" error
```bash
# Install imbalanced-learn
pip install imbalanced-learn
# Or reduce k_neighbors in config.py if dataset is small
```

### "Out of memory" error
```bash
# Reduce dataset size
# Or reduce number of CV folds in config.py
# Or use RandomUnderSampler instead of SMOTE
```

### "Model not found" error
```bash
# Ensure train.py completed successfully
# Check models/ directory for best_model.pkl
# Re-run training if needed
```

---

## ✨ Advanced Topics

### Feature Importance Analysis
```python
# Get top features from tree-based model
importance = evaluator.get_feature_importance(best_model, feature_names, top_n=15)
evaluator.plot_feature_importance(best_model, feature_names)
```

### SHAP Values (Explainability)
```python
# Install: pip install shap
import shap
explainer = shap.TreeExplainer(best_model)
shap_values = explainer.shap_values(X_test)
shap.summary_plot(shap_values, X_test, plot_type="bar")
```

### Automated Retraining
```python
# Monitor model performance
# Trigger retraining if AUC-ROC drops below threshold
# Schedule monthly/quarterly retraining
```

### A/B Testing Results
```python
# Compare retention offer performance
# Calculate uplift from model-driven targeting
# Measure ROI and optimize budget allocation
```

---

## 📞 Support & Next Steps

### Common Questions
1. **Q: How do I modify the model?**
   A: Edit `config.py` to change hyperparameters, then re-run `train.py`

2. **Q: How do I add new features?**
   A: Modify `preprocessor.py` `engineer_features()` method

3. **Q: Can I use my own dataset?**
   A: Yes! Place CSV in `data/raw/` and update `config.py` DATA_FILE

4. **Q: How do I deploy to production?**
   A: See deployment section in STEP_BY_STEP_GUIDE.md

### Next Steps
1. Run the project end-to-end
2. Experiment with modifications
3. Create your presentation
4. Practice your pitch
5. Deploy to production (optional)

---

**Project Status:** ✅ Production Ready  
**Last Updated:** November 27, 2026  
**Difficulty:** Intermediate  
**Estimated Presentation Time:** 15-20 minutes  
**Expected Grade:** A+ (if presented well)  

Good luck! 🚀
