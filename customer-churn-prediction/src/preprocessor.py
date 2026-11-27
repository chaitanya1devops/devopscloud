"""
Data Preprocessing Module
Handles data cleaning, encoding, scaling, and feature engineering
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.utils import resample
from imblearn.over_sampling import SMOTE
import logging

logger = logging.getLogger(__name__)


class DataPreprocessor:
    """
    Preprocess data for machine learning
    """
    
    def __init__(self):
        """Initialize preprocessor"""
        self.scaler = StandardScaler()
        self.preprocessor = None
        self.feature_names = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        
    def handle_missing_values(self, data, strategy='drop'):
        """
        Handle missing values
        
        Args:
            data: DataFrame
            strategy: 'drop' or 'mean' or 'median' or 'forward_fill'
            
        Returns:
            DataFrame with missing values handled
        """
        data_clean = data.copy()
        
        if strategy == 'drop':
            data_clean = data_clean.dropna()
            logger.info(f"Dropped rows with missing values. New shape: {data_clean.shape}")
        
        elif strategy in ['mean', 'median']:
            numerical_cols = data_clean.select_dtypes(include=[np.number]).columns
            data_clean[numerical_cols] = data_clean[numerical_cols].fillna(
                data_clean[numerical_cols].mean() if strategy == 'mean' 
                else data_clean[numerical_cols].median()
            )
            logger.info(f"Filled numerical missing values with {strategy}")
        
        elif strategy == 'forward_fill':
            data_clean = data_clean.fillna(method='ffill')
            logger.info("Forward filled missing values")
        
        return data_clean
    
    def encode_categorical(self, data, categorical_cols, method='onehot'):
        """
        Encode categorical variables
        
        Args:
            data: DataFrame
            categorical_cols: List of categorical column names
            method: 'onehot' or 'label'
            
        Returns:
            DataFrame with encoded categorical variables
        """
        data_encoded = data.copy()
        
        # Drop TotalCharges if it's object type (handle data quality issues)
        if 'TotalCharges' in data_encoded.columns and data_encoded['TotalCharges'].dtype == 'object':
            data_encoded['TotalCharges'] = pd.to_numeric(data_encoded['TotalCharges'], errors='coerce')
            data_encoded = data_encoded.dropna(subset=['TotalCharges'])
            logger.info("Converted TotalCharges to numeric and removed invalid entries")
        
        for col in categorical_cols:
            if col not in data_encoded.columns:
                continue
            
            if method == 'onehot':
                # One-hot encoding
                dummies = pd.get_dummies(data_encoded[col], prefix=col, drop_first=True)
                data_encoded = pd.concat([data_encoded, dummies], axis=1)
                data_encoded = data_encoded.drop(col, axis=1)
            
            elif method == 'label':
                # Label encoding
                le = LabelEncoder()
                data_encoded[col] = le.fit_transform(data_encoded[col].astype(str))
        
        logger.info(f"Encoded {len(categorical_cols)} categorical features using {method} encoding")
        
        return data_encoded
    
    def scale_features(self, X_train, X_test=None):
        """
        Scale numerical features using StandardScaler
        
        Args:
            X_train: Training features
            X_test: Test features (optional)
            
        Returns:
            Scaled X_train and X_test
        """
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        if X_test is not None:
            X_test_scaled = self.scaler.transform(X_test)
            logger.info("Features scaled using StandardScaler")
            return X_train_scaled, X_test_scaled
        
        logger.info("Training features scaled using StandardScaler")
        return X_train_scaled
    
    def handle_imbalanced_data(self, X, y, method='smote', random_state=42):
        """
        Handle imbalanced dataset
        
        Args:
            X: Features
            y: Target
            method: 'smote', 'random_over', 'random_under'
            random_state: Random seed
            
        Returns:
            Balanced X and y
        """
        if method == 'smote':
            smote = SMOTE(random_state=random_state, k_neighbors=5)
            try:
                X_balanced, y_balanced = smote.fit_resample(X, y)
                logger.info(f"Applied SMOTE. New class distribution: {pd.Series(y_balanced).value_counts().to_dict()}")
            except Exception as e:
                logger.warning(f"SMOTE failed: {e}. Using random oversampling instead.")
                return self.handle_imbalanced_data(X, y, 'random_over', random_state)
        
        elif method == 'random_over':
            # Random oversampling of minority class
            X_df = pd.DataFrame(X)
            y_series = pd.Series(y)
            
            # Separate classes
            minority_class = y_series.value_counts().idxmin()
            X_minority = X_df[y_series == minority_class]
            y_minority = y_series[y_series == minority_class]
            
            # Oversample minority
            X_minority_over, y_minority_over = resample(
                X_minority, y_minority,
                n_samples=len(y_series[y_series != minority_class]),
                random_state=random_state
            )
            
            X_majority = X_df[y_series != minority_class]
            y_majority = y_series[y_series != minority_class]
            
            X_balanced = pd.concat([X_majority, X_minority_over])
            y_balanced = pd.concat([y_majority, y_minority_over])
            
            logger.info(f"Applied random oversampling. New class distribution: {y_balanced.value_counts().to_dict()}")
        
        elif method == 'random_under':
            # Random undersampling of majority class
            X_df = pd.DataFrame(X)
            y_series = pd.Series(y)
            
            majority_class = y_series.value_counts().idxmax()
            X_majority = X_df[y_series == majority_class]
            y_majority = y_series[y_series == majority_class]
            
            X_minority = X_df[y_series != majority_class]
            y_minority = y_series[y_series != majority_class]
            
            X_majority_under, y_majority_under = resample(
                X_majority, y_majority,
                n_samples=len(y_minority),
                random_state=random_state
            )
            
            X_balanced = pd.concat([X_majority_under, X_minority])
            y_balanced = pd.concat([y_majority_under, y_minority])
            
            logger.info(f"Applied random undersampling. New class distribution: {y_balanced.value_counts().to_dict()}")
        
        else:
            raise ValueError(f"Unknown balancing method: {method}")
        
        return np.array(X_balanced), np.array(y_balanced)
    
    def engineer_features(self, data):
        """
        Create new features from existing ones
        
        Args:
            data: DataFrame
            
        Returns:
            DataFrame with new features
        """
        data_eng = data.copy()
        
        # Tenure groups
        if 'tenure' in data_eng.columns:
            data_eng['tenure_group'] = pd.cut(data_eng['tenure'], 
                                             bins=[0, 12, 24, 48, 72],
                                             labels=['0-1yr', '1-2yr', '2-4yr', '4yr+'])
            data_eng['tenure_group'] = data_eng['tenure_group'].astype('category').cat.codes
            logger.info("Created tenure_group feature")
        
        # Monthly to total charges ratio
        if 'MonthlyCharges' in data_eng.columns and 'TotalCharges' in data_eng.columns:
            data_eng['charge_ratio'] = data_eng['TotalCharges'] / (data_eng['MonthlyCharges'] + 1)
            logger.info("Created charge_ratio feature")
        
        # Total services used
        service_cols = [col for col in data_eng.columns if col.startswith(('OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies'))]
        if service_cols:
            data_eng['total_services'] = (data_eng[service_cols] == 'Yes').sum(axis=1)
            logger.info("Created total_services feature")
        
        return data_eng
    
    def create_train_test_split(self, X, y, test_size=0.2, random_state=42, stratify=True):
        """
        Create train-test split
        
        Args:
            X: Features
            y: Target
            test_size: Test set proportion
            random_state: Random seed
            stratify: Whether to stratify split
            
        Returns:
            X_train, X_test, y_train, y_test
        """
        stratify_col = y if stratify else None
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=random_state,
            stratify=stratify_col
        )
        
        logger.info(f"Train-test split created. Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")
        logger.info(f"Train class distribution: {pd.Series(y_train).value_counts().to_dict()}")
        logger.info(f"Test class distribution: {pd.Series(y_test).value_counts().to_dict()}")
        
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        
        return X_train, X_test, y_train, y_test
    
    def preprocess_pipeline(self, data, target_col, categorical_cols, 
                           test_size=0.2, handle_imbalance=True, random_state=42):
        """
        Complete preprocessing pipeline
        
        Args:
            data: DataFrame
            target_col: Target column name
            categorical_cols: List of categorical columns
            test_size: Test set proportion
            handle_imbalance: Whether to handle class imbalance
            random_state: Random seed
            
        Returns:
            X_train, X_test, y_train, y_test (processed)
        """
        logger.info("Starting preprocessing pipeline...")
        
        # Separate features and target
        X = data.drop(target_col, axis=1)
        y = data[target_col]
        
        # Handle missing values
        X = self.handle_missing_values(X)
        y = y[X.index]  # Align y with X
        
        # Encode target
        if y.dtype == 'object':
            le = LabelEncoder()
            y = le.fit_transform(y)
        
        # Feature engineering
        X = self.engineer_features(X)
        
        # Encode categorical variables
        X = self.encode_categorical(X, categorical_cols)
        
        # Store feature names
        self.feature_names = X.columns.tolist()
        
        # Train-test split
        X_train, X_test, y_train, y_test = self.create_train_test_split(
            X, y, test_size, random_state, stratify=True
        )
        
        # Scale features
        X_train, X_test = self.scale_features(X_train, X_test)
        
        # Handle imbalanced data
        if handle_imbalance:
            X_train, y_train = self.handle_imbalanced_data(X_train, y_train, method='smote')
        
        logger.info("Preprocessing pipeline completed successfully")
        
        return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("DataPreprocessor module ready for use")
