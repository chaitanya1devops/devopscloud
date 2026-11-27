"""
Model Training Module
Trains multiple classification models and performs hyperparameter tuning
"""

import pandas as pd
import numpy as np
import logging
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
import xgboost as xgb
from tensorflow import keras
from tensorflow.keras import layers
import joblib

logger = logging.getLogger(__name__)


class ModelTrainer:
    """
    Train and compare multiple classification models
    """
    
    def __init__(self, random_state=42):
        """
        Initialize ModelTrainer
        
        Args:
            random_state: Random seed for reproducibility
        """
        self.random_state = random_state
        self.models = {}
        self.best_model = None
        self.model_scores = {}
        
    def train_logistic_regression(self, X_train, y_train, hyperparams=None, cv=5):
        """
        Train Logistic Regression model
        
        Args:
            X_train: Training features
            y_train: Training target
            hyperparams: Dictionary of hyperparameters to tune
            cv: Number of cross-validation folds
            
        Returns:
            Trained model
        """
        logger.info("Training Logistic Regression...")
        
        if hyperparams is None:
            hyperparams = {
                'C': [0.001, 0.01, 0.1, 1, 10],
                'max_iter': [1000],
                'solver': ['lbfgs']
            }
        
        lr = LogisticRegression(random_state=self.random_state)
        grid_search = GridSearchCV(lr, hyperparams, cv=cv, scoring='roc_auc', n_jobs=-1)
        grid_search.fit(X_train, y_train)
        
        logger.info(f"Best params: {grid_search.best_params_}")
        logger.info(f"Best CV score (ROC-AUC): {grid_search.best_score_:.4f}")
        
        self.models['logistic_regression'] = grid_search.best_estimator_
        
        return grid_search.best_estimator_
    
    def train_random_forest(self, X_train, y_train, hyperparams=None, cv=5):
        """
        Train Random Forest model
        
        Args:
            X_train: Training features
            y_train: Training target
            hyperparams: Dictionary of hyperparameters to tune
            cv: Number of cross-validation folds
            
        Returns:
            Trained model
        """
        logger.info("Training Random Forest...")
        
        if hyperparams is None:
            hyperparams = {
                'n_estimators': [100, 200],
                'max_depth': [10, 20, 30],
                'min_samples_split': [5, 10],
                'min_samples_leaf': [2, 4]
            }
        
        rf = RandomForestClassifier(random_state=self.random_state, n_jobs=-1)
        grid_search = GridSearchCV(rf, hyperparams, cv=cv, scoring='roc_auc', n_jobs=-1)
        grid_search.fit(X_train, y_train)
        
        logger.info(f"Best params: {grid_search.best_params_}")
        logger.info(f"Best CV score (ROC-AUC): {grid_search.best_score_:.4f}")
        
        self.models['random_forest'] = grid_search.best_estimator_
        
        return grid_search.best_estimator_
    
    def train_xgboost(self, X_train, y_train, hyperparams=None, cv=5):
        """
        Train XGBoost model
        
        Args:
            X_train: Training features
            y_train: Training target
            hyperparams: Dictionary of hyperparameters to tune
            cv: Number of cross-validation folds
            
        Returns:
            Trained model
        """
        logger.info("Training XGBoost...")
        
        if hyperparams is None:
            hyperparams = {
                'n_estimators': [100, 200],
                'learning_rate': [0.01, 0.1],
                'max_depth': [3, 5, 7],
                'subsample': [0.7, 0.9],
                'colsample_bytree': [0.7, 0.9]
            }
        
        xgb_model = xgb.XGBClassifier(
            random_state=self.random_state,
            use_label_encoder=False,
            eval_metric='logloss'
        )
        grid_search = GridSearchCV(xgb_model, hyperparams, cv=cv, scoring='roc_auc', n_jobs=-1)
        grid_search.fit(X_train, y_train)
        
        logger.info(f"Best params: {grid_search.best_params_}")
        logger.info(f"Best CV score (ROC-AUC): {grid_search.best_score_:.4f}")
        
        self.models['xgboost'] = grid_search.best_estimator_
        
        return grid_search.best_estimator_
    
    def train_svm(self, X_train, y_train, hyperparams=None, cv=5):
        """
        Train Support Vector Machine model
        
        Args:
            X_train: Training features
            y_train: Training target
            hyperparams: Dictionary of hyperparameters to tune
            cv: Number of cross-validation folds
            
        Returns:
            Trained model
        """
        logger.info("Training SVM...")
        
        if hyperparams is None:
            hyperparams = {
                'C': [0.1, 1, 10],
                'kernel': ['rbf'],
                'gamma': ['scale', 'auto']
            }
        
        svm = SVC(probability=True, random_state=self.random_state)
        grid_search = GridSearchCV(svm, hyperparams, cv=cv, scoring='roc_auc', n_jobs=-1)
        grid_search.fit(X_train, y_train)
        
        logger.info(f"Best params: {grid_search.best_params_}")
        logger.info(f"Best CV score (ROC-AUC): {grid_search.best_score_:.4f}")
        
        self.models['svm'] = grid_search.best_estimator_
        
        return grid_search.best_estimator_
    
    def train_neural_network(self, X_train, y_train, epochs=50, batch_size=32):
        """
        Train Deep Neural Network
        
        Args:
            X_train: Training features
            y_train: Training target
            epochs: Number of training epochs
            batch_size: Batch size for training
            
        Returns:
            Trained model
        """
        logger.info("Training Neural Network...")
        
        # Build model
        model = keras.Sequential([
            layers.Dense(128, activation='relu', input_shape=(X_train.shape[1],)),
            layers.Dropout(0.3),
            layers.Dense(64, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(32, activation='relu'),
            layers.Dropout(0.2),
            layers.Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy', keras.metrics.AUC()]
        )
        
        # Train model
        history = model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.2,
            verbose=0
        )
        
        logger.info(f"Neural Network training completed")
        logger.info(f"Final training accuracy: {history.history['accuracy'][-1]:.4f}")
        logger.info(f"Final validation accuracy: {history.history['val_accuracy'][-1]:.4f}")
        
        self.models['neural_network'] = model
        
        return model
    
    def train_all_models(self, X_train, y_train, cv=5):
        """
        Train all available models
        
        Args:
            X_train: Training features
            y_train: Training target
            cv: Number of cross-validation folds
            
        Returns:
            Dictionary of trained models
        """
        logger.info("Training all models...")
        logger.info(f"Training data shape: {X_train.shape}")
        
        self.train_logistic_regression(X_train, y_train, cv=cv)
        self.train_random_forest(X_train, y_train, cv=cv)
        self.train_xgboost(X_train, y_train, cv=cv)
        self.train_svm(X_train, y_train, cv=cv)
        self.train_neural_network(X_train, y_train)
        
        logger.info(f"All models trained. Total models: {len(self.models)}")
        
        return self.models
    
    def save_model(self, model, model_name, path):
        """
        Save model to disk
        
        Args:
            model: Model object
            model_name: Name of the model
            path: Path to save
        """
        try:
            if model_name == 'neural_network':
                model.save(path)
            else:
                joblib.dump(model, path)
            logger.info(f"Model saved: {path}")
        except Exception as e:
            logger.error(f"Error saving model: {e}")
    
    def load_model(self, model_name, path):
        """
        Load model from disk
        
        Args:
            model_name: Name of the model
            path: Path to load from
            
        Returns:
            Loaded model
        """
        try:
            if model_name == 'neural_network':
                model = keras.models.load_model(path)
            else:
                model = joblib.load(path)
            logger.info(f"Model loaded: {path}")
            return model
        except Exception as e:
            logger.error(f"Error loading model: {e}")
    
    def set_best_model(self, model_name):
        """
        Set best model
        
        Args:
            model_name: Name of best model
        """
        if model_name in self.models:
            self.best_model = self.models[model_name]
            logger.info(f"Best model set: {model_name}")
        else:
            logger.error(f"Model not found: {model_name}")
    
    def get_model(self, model_name):
        """
        Get specific model
        
        Args:
            model_name: Name of model
            
        Returns:
            Model object
        """
        return self.models.get(model_name)
    
    def get_all_models(self):
        """
        Get all trained models
        
        Returns:
            Dictionary of all models
        """
        return self.models


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("ModelTrainer module ready for use")
