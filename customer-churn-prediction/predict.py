"""
Prediction Script
Make predictions on new data using trained model
"""

import pandas as pd
import numpy as np
import joblib
import logging
import argparse
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from preprocessor import DataPreprocessor
import config

logger = logging.getLogger(__name__)


class ChurnPredictor:
    """
    Make predictions using trained model
    """
    
    def __init__(self, model_path=None, scaler_path=None, feature_names_path=None):
        """
        Initialize ChurnPredictor
        
        Args:
            model_path: Path to trained model
            scaler_path: Path to scaler
            feature_names_path: Path to feature names
        """
        self.model_path = model_path or config.MODELS_DIR / 'best_model.pkl'
        self.scaler_path = scaler_path or config.MODELS_DIR / 'scaler.pkl'
        self.feature_names_path = feature_names_path or config.MODELS_DIR / 'feature_names.pkl'
        
        self.model = None
        self.scaler = None
        self.feature_names = None
        self.preprocessor = DataPreprocessor()
        
        self.load_models()
    
    def load_models(self):
        """Load trained model, scaler, and feature names"""
        try:
            self.model = joblib.load(self.model_path)
            self.scaler = joblib.load(self.scaler_path)
            self.feature_names = joblib.load(self.feature_names_path)
            logger.info("Model, scaler, and feature names loaded successfully")
        except FileNotFoundError as e:
            logger.error(f"Model files not found: {e}")
            raise
    
    def preprocess_input(self, data):
        """
        Preprocess input data
        
        Args:
            data: DataFrame with new data
            
        Returns:
            Preprocessed features
        """
        # Handle missing values
        data_clean = self.preprocessor.handle_missing_values(data)
        
        # Encode categorical
        data_encoded = self.preprocessor.encode_categorical(
            data_clean,
            config.CATEGORICAL_FEATURES,
            method='onehot'
        )
        
        # Feature engineering
        data_eng = self.preprocessor.engineer_features(data_encoded)
        
        # Align with training features
        for col in self.feature_names:
            if col not in data_eng.columns:
                data_eng[col] = 0
        
        # Keep only training features in correct order
        X = data_eng[self.feature_names]
        
        # Scale
        X_scaled = self.scaler.transform(X)
        
        return X_scaled
    
    def predict(self, data, return_proba=True):
        """
        Make predictions
        
        Args:
            data: DataFrame with new data
            return_proba: Whether to return probabilities
            
        Returns:
            Predictions and probabilities
        """
        try:
            # Preprocess
            X = self.preprocess_input(data)
            
            # Predict
            predictions = self.model.predict(X)
            
            if return_proba:
                try:
                    probabilities = self.model.predict_proba(X)[:, 1]
                except:
                    probabilities = None
            else:
                probabilities = None
            
            return predictions, probabilities
        
        except Exception as e:
            logger.error(f"Prediction failed: {e}")
            raise
    
    def predict_batch(self, data_path, output_path=None):
        """
        Make batch predictions
        
        Args:
            data_path: Path to CSV file
            output_path: Path to save predictions
            
        Returns:
            DataFrame with predictions
        """
        # Load data
        data = pd.read_csv(data_path)
        
        # Make predictions
        predictions, probabilities = self.predict(data)
        
        # Create results
        results = pd.DataFrame({
            'customerID': data.get('customerID', range(len(data))),
            'churn_prediction': predictions,
            'churn_probability': probabilities if probabilities is not None else 0
        })
        
        # Map predictions
        results['churn_prediction'] = results['churn_prediction'].map({0: 'No', 1: 'Yes'})
        
        # Save if output path provided
        if output_path:
            results.to_csv(output_path, index=False)
            logger.info(f"Predictions saved to {output_path}")
        
        return results


def main():
    """
    Main prediction function
    """
    parser = argparse.ArgumentParser(description='Make churn predictions')
    parser.add_argument('--input', type=str, required=True, help='Input CSV file')
    parser.add_argument('--output', type=str, help='Output CSV file')
    parser.add_argument('--model', type=str, help='Path to model')
    parser.add_argument('--scaler', type=str, help='Path to scaler')
    parser.add_argument('--features', type=str, help='Path to feature names')
    
    args = parser.parse_args()
    
    # Initialize predictor
    predictor = ChurnPredictor(
        model_path=args.model,
        scaler_path=args.scaler,
        feature_names_path=args.features
    )
    
    # Make predictions
    results = predictor.predict_batch(args.input, args.output)
    
    print("\n" + "="*80)
    print("PREDICTIONS")
    print("="*80)
    print(results.head(10))
    print(f"\nTotal predictions: {len(results)}")
    print(f"Churn predictions: {(results['churn_prediction'] == 'Yes').sum()}")
    print(f"No churn predictions: {(results['churn_prediction'] == 'No').sum()}")
    
    return results


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    try:
        results = main()
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        sys.exit(1)
