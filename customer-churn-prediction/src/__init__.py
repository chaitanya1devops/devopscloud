"""
Customer Churn Prediction ML Project
Complete machine learning pipeline for customer churn prediction
"""

__version__ = "1.0.0"
__author__ = "Data Science Team"
__description__ = "End-to-end ML project for predicting customer churn"

from .data_loader import DataLoader, TargetAnalyzer
from .preprocessor import DataPreprocessor
from .model_trainer import ModelTrainer
from .evaluator import ModelEvaluator

__all__ = [
    'DataLoader',
    'TargetAnalyzer',
    'DataPreprocessor',
    'ModelTrainer',
    'ModelEvaluator'
]
