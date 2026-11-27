"""
Model Evaluation Module
Comprehensive evaluation metrics and visualizations
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import logging
from sklearn.metrics import (
    confusion_matrix, classification_report, roc_auc_score,
    roc_curve, auc, precision_recall_curve, f1_score,
    accuracy_score, precision_score, recall_score
)

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """
    Evaluate and visualize model performance
    """
    
    def __init__(self, figsize=(12, 8)):
        """
        Initialize ModelEvaluator
        
        Args:
            figsize: Default figure size
        """
        self.figsize = figsize
        self.results = {}
        self.predictions = {}
        
    def evaluate_model(self, model, X_test, y_test, model_name):
        """
        Evaluate single model
        
        Args:
            model: Trained model
            X_test: Test features
            y_test: Test target
            model_name: Name of the model
            
        Returns:
            Dictionary with evaluation metrics
        """
        logger.info(f"Evaluating {model_name}...")
        
        # Predictions
        y_pred = model.predict(X_test)
        
        # Probabilities for ROC-AUC
        try:
            if hasattr(model, 'predict_proba'):
                y_pred_proba = model.predict_proba(X_test)[:, 1]
            else:
                y_pred_proba = model.predict(X_test)
        except:
            y_pred_proba = y_pred
        
        # Metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        
        results = {
            'model_name': model_name,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'roc_auc': roc_auc,
            'confusion_matrix': cm,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba,
            'y_test': y_test
        }
        
        self.results[model_name] = results
        self.predictions[model_name] = y_pred
        
        logger.info(f"{model_name} - Accuracy: {accuracy:.4f}, ROC-AUC: {roc_auc:.4f}")
        
        return results
    
    def print_classification_report(self, model_name):
        """
        Print detailed classification report
        
        Args:
            model_name: Name of the model
        """
        if model_name not in self.results:
            logger.error(f"Model results not found: {model_name}")
            return
        
        result = self.results[model_name]
        
        print(f"\n{'='*60}")
        print(f"CLASSIFICATION REPORT: {model_name.upper()}")
        print(f"{'='*60}")
        print(f"Accuracy:  {result['accuracy']:.4f}")
        print(f"Precision: {result['precision']:.4f}")
        print(f"Recall:    {result['recall']:.4f}")
        print(f"F1-Score:  {result['f1_score']:.4f}")
        print(f"ROC-AUC:   {result['roc_auc']:.4f}")
        
        # Confusion matrix
        cm = result['confusion_matrix']
        print(f"\nConfusion Matrix:")
        print(f"  TN: {cm[0, 0]}, FP: {cm[0, 1]}")
        print(f"  FN: {cm[1, 0]}, TP: {cm[1, 1]}")
        
        # Classification report
        print("\nDetailed Classification Report:")
        print(classification_report(result['y_test'], result['y_pred']))
    
    def compare_models(self):
        """
        Compare all evaluated models
        
        Returns:
            DataFrame with comparison
        """
        comparison_data = []
        
        for model_name, result in self.results.items():
            comparison_data.append({
                'Model': model_name,
                'Accuracy': result['accuracy'],
                'Precision': result['precision'],
                'Recall': result['recall'],
                'F1-Score': result['f1_score'],
                'ROC-AUC': result['roc_auc']
            })
        
        df_comparison = pd.DataFrame(comparison_data).sort_values('ROC-AUC', ascending=False)
        
        print("\n" + "="*80)
        print("MODEL COMPARISON")
        print("="*80)
        print(df_comparison.to_string(index=False))
        
        return df_comparison
    
    def plot_confusion_matrix(self, model_name, figsize=(8, 6)):
        """
        Plot confusion matrix
        
        Args:
            model_name: Name of the model
            figsize: Figure size
        """
        if model_name not in self.results:
            logger.error(f"Model results not found: {model_name}")
            return
        
        result = self.results[model_name]
        cm = result['confusion_matrix']
        
        plt.figure(figsize=figsize)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.title(f'Confusion Matrix - {model_name}')
        plt.tight_layout()
        
        return plt.gcf()
    
    def plot_roc_curve(self, model_name, figsize=(8, 6)):
        """
        Plot ROC curve
        
        Args:
            model_name: Name of the model
            figsize: Figure size
        """
        if model_name not in self.results:
            logger.error(f"Model results not found: {model_name}")
            return
        
        result = self.results[model_name]
        
        fpr, tpr, _ = roc_curve(result['y_test'], result['y_pred_proba'])
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=figsize)
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve - {model_name}')
        plt.legend(loc="lower right")
        plt.tight_layout()
        
        return plt.gcf()
    
    def plot_model_comparison(self, metric='ROC-AUC', figsize=(10, 6)):
        """
        Plot model comparison
        
        Args:
            metric: Metric to compare ('ROC-AUC', 'Accuracy', 'F1-Score', etc.)
            figsize: Figure size
        """
        df_comparison = self.compare_models()
        
        plt.figure(figsize=figsize)
        bars = plt.bar(df_comparison['Model'], df_comparison[metric], color='steelblue')
        plt.ylabel(metric)
        plt.title(f'Model Comparison - {metric}')
        plt.xticks(rotation=45, ha='right')
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.4f}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        return plt.gcf()
    
    def plot_precision_recall_curve(self, model_name, figsize=(8, 6)):
        """
        Plot Precision-Recall curve
        
        Args:
            model_name: Name of the model
            figsize: Figure size
        """
        if model_name not in self.results:
            logger.error(f"Model results not found: {model_name}")
            return
        
        result = self.results[model_name]
        
        precision, recall, _ = precision_recall_curve(result['y_test'], result['y_pred_proba'])
        
        plt.figure(figsize=figsize)
        plt.plot(recall, precision, color='darkblue', lw=2)
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title(f'Precision-Recall Curve - {model_name}')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.tight_layout()
        
        return plt.gcf()
    
    def get_feature_importance(self, model, feature_names, top_n=15):
        """
        Get feature importance from tree-based models
        
        Args:
            model: Trained model (tree-based)
            feature_names: List of feature names
            top_n: Number of top features to return
            
        Returns:
            DataFrame with feature importance
        """
        try:
            importance = model.feature_importances_
            features_df = pd.DataFrame({
                'feature': feature_names,
                'importance': importance
            }).sort_values('importance', ascending=False)
            
            return features_df.head(top_n)
        except AttributeError:
            logger.warning("Model does not have feature_importances_ attribute")
            return None
    
    def plot_feature_importance(self, model, feature_names, top_n=15, figsize=(10, 8)):
        """
        Plot feature importance
        
        Args:
            model: Trained model
            feature_names: List of feature names
            top_n: Number of top features to plot
            figsize: Figure size
        """
        features_df = self.get_feature_importance(model, feature_names, top_n)
        
        if features_df is None:
            return
        
        plt.figure(figsize=figsize)
        plt.barh(range(len(features_df)), features_df['importance'])
        plt.yticks(range(len(features_df)), features_df['feature'])
        plt.xlabel('Importance')
        plt.title(f'Top {top_n} Feature Importances')
        plt.tight_layout()
        
        return plt.gcf()
    
    def generate_report(self, model_names=None, save_path=None):
        """
        Generate comprehensive evaluation report
        
        Args:
            model_names: List of model names (default: all)
            save_path: Path to save report
            
        Returns:
            Report string
        """
        if model_names is None:
            model_names = list(self.results.keys())
        
        report = "="*80 + "\n"
        report += "MODEL EVALUATION REPORT\n"
        report += "="*80 + "\n\n"
        
        for model_name in model_names:
            if model_name not in self.results:
                continue
            
            result = self.results[model_name]
            report += f"\n{model_name.upper()}\n"
            report += "-"*80 + "\n"
            report += f"Accuracy:  {result['accuracy']:.4f}\n"
            report += f"Precision: {result['precision']:.4f}\n"
            report += f"Recall:    {result['recall']:.4f}\n"
            report += f"F1-Score:  {result['f1_score']:.4f}\n"
            report += f"ROC-AUC:   {result['roc_auc']:.4f}\n"
        
        if save_path:
            with open(save_path, 'w') as f:
                f.write(report)
            logger.info(f"Report saved to {save_path}")
        
        return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("ModelEvaluator module ready for use")
