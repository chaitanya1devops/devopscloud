"""
Data Loading and Exploration Module
Handles loading and initial exploration of the dataset
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class DataLoader:
    """
    Load and explore customer churn dataset
    """
    
    def __init__(self, data_path=None):
        """
        Initialize DataLoader
        
        Args:
            data_path: Path to CSV file
        """
        self.data_path = data_path
        self.data = None
        self.original_data = None
        
    def load_data(self, path=None):
        """
        Load data from CSV file
        
        Args:
            path: Path to CSV file
            
        Returns:
            DataFrame with loaded data
        """
        try:
            path = path or self.data_path
            
            if path is None:
                raise ValueError("Data path not provided")
            
            # Read CSV
            self.data = pd.read_csv(path)
            self.original_data = self.data.copy()
            
            logger.info(f"Data loaded successfully from {path}")
            logger.info(f"Shape: {self.data.shape}")
            
            return self.data
            
        except FileNotFoundError:
            logger.error(f"File not found: {path}")
            raise
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            raise
    
    def get_basic_info(self):
        """
        Get basic information about the dataset
        
        Returns:
            Dictionary with basic info
        """
        if self.data is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        info = {
            'shape': self.data.shape,
            'columns': self.data.columns.tolist(),
            'dtypes': self.data.dtypes.to_dict(),
            'missing_values': self.data.isnull().sum().to_dict(),
            'missing_percentage': (self.data.isnull().sum() / len(self.data) * 100).to_dict(),
            'duplicates': self.data.duplicated().sum(),
            'memory_usage': self.data.memory_usage(deep=True).sum() / 1024**2  # MB
        }
        
        return info
    
    def get_descriptive_stats(self):
        """
        Get descriptive statistics
        
        Returns:
            DataFrame with descriptive statistics
        """
        if self.data is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        return self.data.describe()
    
    def get_missing_analysis(self):
        """
        Analyze missing values in detail
        
        Returns:
            DataFrame with missing value analysis
        """
        if self.data is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        missing = pd.DataFrame({
            'Column': self.data.columns,
            'Missing_Count': self.data.isnull().sum().values,
            'Missing_Percentage': (self.data.isnull().sum() / len(self.data) * 100).values,
            'Data_Type': self.data.dtypes.values,
            'Non_Missing': self.data.notnull().sum().values
        })
        
        return missing[missing['Missing_Count'] > 0].sort_values('Missing_Percentage', ascending=False)
    
    def get_categorical_analysis(self):
        """
        Analyze categorical columns
        
        Returns:
            Dictionary with categorical analysis
        """
        if self.data is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        categorical_cols = self.data.select_dtypes(include=['object']).columns
        
        analysis = {}
        for col in categorical_cols:
            analysis[col] = {
                'unique_values': self.data[col].nunique(),
                'value_counts': self.data[col].value_counts().to_dict(),
                'mode': self.data[col].mode()[0] if not self.data[col].mode().empty else None
            }
        
        return analysis
    
    def get_numerical_analysis(self):
        """
        Analyze numerical columns
        
        Returns:
            DataFrame with numerical analysis
        """
        if self.data is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        numerical_cols = self.data.select_dtypes(include=[np.number]).columns
        
        return self.data[numerical_cols].describe()
    
    def print_summary(self):
        """
        Print comprehensive data summary
        """
        if self.data is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        info = self.get_basic_info()
        
        print("\n" + "="*60)
        print("DATASET SUMMARY")
        print("="*60)
        print(f"\nShape: {info['shape'][0]} rows × {info['shape'][1]} columns")
        print(f"Memory Usage: {info['memory_usage']:.2f} MB")
        print(f"Duplicate Rows: {info['duplicates']}")
        
        print("\n" + "-"*60)
        print("MISSING VALUES")
        print("-"*60)
        missing = self.get_missing_analysis()
        if len(missing) == 0:
            print("No missing values found!")
        else:
            print(missing.to_string())
        
        print("\n" + "-"*60)
        print("DATA TYPES")
        print("-"*60)
        for col, dtype in info['dtypes'].items():
            print(f"{col}: {dtype}")
        
        print("\n" + "-"*60)
        print("NUMERICAL FEATURES STATISTICS")
        print("-"*60)
        print(self.get_numerical_analysis().to_string())
        
        print("\n" + "-"*60)
        print("CATEGORICAL FEATURES")
        print("-"*60)
        categorical_analysis = self.get_categorical_analysis()
        for col, stats in categorical_analysis.items():
            print(f"\n{col}:")
            print(f"  Unique Values: {stats['unique_values']}")
            print(f"  Mode: {stats['mode']}")
            print(f"  Value Counts: {stats['value_counts']}")


class TargetAnalyzer:
    """
    Analyze target variable (Churn)
    """
    
    def __init__(self, data, target_col='Churn'):
        """
        Initialize TargetAnalyzer
        
        Args:
            data: DataFrame with data
            target_col: Name of target column
        """
        self.data = data
        self.target_col = target_col
    
    def get_distribution(self):
        """
        Get target variable distribution
        
        Returns:
            Series with value counts
        """
        return self.data[self.target_col].value_counts()
    
    def get_distribution_percentage(self):
        """
        Get target variable distribution in percentage
        
        Returns:
            Series with percentage distribution
        """
        return self.data[self.target_col].value_counts(normalize=True) * 100
    
    def get_class_imbalance_ratio(self):
        """
        Calculate class imbalance ratio
        
        Returns:
            Float with imbalance ratio
        """
        distribution = self.get_distribution()
        majority = distribution.max()
        minority = distribution.min()
        return majority / minority
    
    def print_analysis(self):
        """
        Print target variable analysis
        """
        print("\n" + "="*60)
        print(f"TARGET VARIABLE ANALYSIS: {self.target_col}")
        print("="*60)
        
        distribution = self.get_distribution()
        percentage = self.get_distribution_percentage()
        
        print("\nValue Counts:")
        for value, count in distribution.items():
            print(f"  {value}: {count} ({percentage[value]:.2f}%)")
        
        print(f"\nClass Imbalance Ratio: {self.get_class_imbalance_ratio():.2f}")
        print(f"Minority Class: {distribution.idxmin()} ({distribution.min()} samples)")
        print(f"Majority Class: {distribution.idxmax()} ({distribution.max()} samples)")


if __name__ == "__main__":
    # Example usage
    from pathlib import Path
    
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    
    # Load data
    data_path = Path(__file__).parent / 'data' / 'raw' / 'WA_Fn-UseC_-Telco-Customer-Churn.csv'
    
    loader = DataLoader(data_path)
    data = loader.load_data()
    
    # Print summary
    loader.print_summary()
    
    # Analyze target
    target_analyzer = TargetAnalyzer(data)
    target_analyzer.print_analysis()
