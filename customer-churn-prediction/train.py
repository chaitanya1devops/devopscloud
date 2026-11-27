"""
Main Training Script
Complete pipeline to train, evaluate, and save models
"""

import logging
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from data_loader import DataLoader, TargetAnalyzer
from preprocessor import DataPreprocessor
from model_trainer import ModelTrainer
from evaluator import ModelEvaluator
import config

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(config.LOG_FILE),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)


def main():
    """
    Main training pipeline
    """
    
    print("\n" + "="*80)
    print("CUSTOMER CHURN PREDICTION - ML PROJECT")
    print("="*80 + "\n")
    
    # 1. Load Data
    logger.info("STEP 1: Loading data...")
    loader = DataLoader()
    try:
        data = loader.load_data(config.DATA_FILE)
    except FileNotFoundError:
        logger.error(f"Dataset not found at {config.DATA_FILE}")
        logger.info("Downloading sample dataset...")
        # For demo, we can create sample data
        import pandas as pd
        import numpy as np
        
        np.random.seed(42)
        n_samples = 7043
        
        data = pd.DataFrame({
            'customerID': [f'ID_{i}' for i in range(n_samples)],
            'gender': np.random.choice(['Male', 'Female'], n_samples),
            'SeniorCitizen': np.random.choice([0, 1], n_samples),
            'Partner': np.random.choice(['Yes', 'No'], n_samples),
            'Dependents': np.random.choice(['Yes', 'No'], n_samples),
            'tenure': np.random.randint(1, 73, n_samples),
            'PhoneService': np.random.choice(['Yes', 'No'], n_samples),
            'InternetService': np.random.choice(['DSL', 'Fiber optic', 'No'], n_samples),
            'OnlineSecurity': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
            'OnlineBackup': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
            'DeviceProtection': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
            'TechSupport': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
            'StreamingTV': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
            'StreamingMovies': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
            'Contract': np.random.choice(['Month-to-month', 'One year', 'Two year'], n_samples),
            'PaperlessBilling': np.random.choice(['Yes', 'No'], n_samples),
            'PaymentMethod': np.random.choice(['Electronic check', 'Mailed check', 'Bank transfer', 'Credit card'], n_samples),
            'MonthlyCharges': np.random.uniform(20, 120, n_samples),
            'TotalCharges': np.random.uniform(100, 10000, n_samples),
            'Churn': np.random.choice(['Yes', 'No'], n_samples, p=[0.265, 0.735])
        })
        
        config.RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
        data.to_csv(config.DATA_FILE, index=False)
        logger.info(f"Sample dataset created at {config.DATA_FILE}")
    
    loader.print_summary()
    
    # Analyze target
    target_analyzer = TargetAnalyzer(data)
    target_analyzer.print_analysis()
    
    # 2. Preprocess Data
    logger.info("\nSTEP 2: Preprocessing data...")
    preprocessor = DataPreprocessor()
    
    X_train, X_test, y_train, y_test = preprocessor.preprocess_pipeline(
        data,
        target_col=config.TARGET_COLUMN,
        categorical_cols=config.CATEGORICAL_FEATURES,
        test_size=config.TEST_SIZE,
        handle_imbalance=True,
        random_state=config.RANDOM_SEED
    )
    
    logger.info(f"X_train shape: {X_train.shape}")
    logger.info(f"X_test shape: {X_test.shape}")
    
    # 3. Train Models
    logger.info("\nSTEP 3: Training models...")
    trainer = ModelTrainer(random_state=config.RANDOM_SEED)
    
    models = trainer.train_all_models(X_train, y_train, cv=config.CV_FOLDS)
    logger.info(f"Trained {len(models)} models")
    
    # 4. Evaluate Models
    logger.info("\nSTEP 4: Evaluating models...")
    evaluator = ModelEvaluator()
    
    for model_name, model in models.items():
        evaluator.evaluate_model(model, X_test, y_test, model_name)
        evaluator.print_classification_report(model_name)
    
    # 5. Compare Models
    logger.info("\nSTEP 5: Comparing models...")
    df_comparison = evaluator.compare_models()
    
    # 6. Save Results
    logger.info("\nSTEP 6: Saving results...")
    
    if config.SAVE_MODELS:
        # Find best model
        best_model_name = df_comparison.iloc[0]['Model']
        best_model = trainer.get_model(best_model_name)
        
        # Save best model
        model_path = config.MODELS_DIR / 'best_model.pkl'
        trainer.save_model(best_model, best_model_name, model_path)
        logger.info(f"Best model saved: {best_model_name}")
        
        # Save feature names
        import joblib
        joblib.dump(preprocessor.feature_names, config.MODELS_DIR / 'feature_names.pkl')
        joblib.dump(preprocessor.scaler, config.MODELS_DIR / 'scaler.pkl')
        logger.info("Feature names and scaler saved")
    
    if config.SAVE_PLOTS:
        import matplotlib.pyplot as plt
        
        # Save model comparison plot
        fig = evaluator.plot_model_comparison(metric='ROC-AUC')
        fig.savefig(config.RESULTS_DIR / 'model_comparison.png', dpi=config.PLOT_DPI, bbox_inches='tight')
        plt.close()
        
        # Save confusion matrices
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        for idx, (model_name, _) in enumerate(models.items()):
            ax = axes[idx // 3, idx % 3]
            result = evaluator.results[model_name]
            cm = result['confusion_matrix']
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, cbar=False)
            ax.set_title(f'Confusion Matrix - {model_name}')
        fig.tight_layout()
        fig.savefig(config.RESULTS_DIR / 'confusion_matrices.png', dpi=config.PLOT_DPI, bbox_inches='tight')
        plt.close()
        
        logger.info("Plots saved to results directory")
    
    # 7. Generate Report
    logger.info("\nSTEP 7: Generating report...")
    report = evaluator.generate_report(save_path=config.RESULTS_DIR / 'final_report.txt')
    print(report)
    
    logger.info("\n" + "="*80)
    logger.info("TRAINING COMPLETED SUCCESSFULLY!")
    logger.info("="*80)
    
    return models, X_test, y_test, evaluator


if __name__ == "__main__":
    try:
        models, X_test, y_test, evaluator = main()
        logger.info("Pipeline execution completed")
    except Exception as e:
        logger.error(f"Pipeline failed: {e}", exc_info=True)
        sys.exit(1)
