"""
Model Training Module
Trains the Random Forest Classifier for churn prediction
"""

import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, confusion_matrix, classification_report, roc_auc_score
)


class ChurnPredictor:
    def __init__(self, n_estimators=100, random_state=42):
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=-1
        )
        self.feature_names = None
        self.feature_importance = None
    
    def train(self, X_train, y_train):
        """Train the Random Forest model"""
        print("Training Random Forest Classifier...")
        self.model.fit(X_train, y_train)
        self.feature_importance = self.model.feature_importances_
        print("Model training completed!")
    
    def predict(self, X_test):
        """Make predictions on test data"""
        return self.model.predict(X_test)
    
    def predict_proba(self, X_test):
        """Get prediction probabilities"""
        return self.model.predict_proba(X_test)
    
    def evaluate(self, X_test, y_test):
        """Evaluate model performance"""
        y_pred = self.predict(X_test)
        y_pred_proba = self.predict_proba(X_test)[:, 1]
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        
        print("\n" + "="*50)
        print("MODEL PERFORMANCE METRICS")
        print("="*50)
        print(f"Accuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1-Score:  {f1:.4f}")
        print(f"ROC-AUC:   {roc_auc:.4f}")
        print("="*50)
        
        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, y_pred))
        
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'roc_auc': roc_auc,
            'confusion_matrix': confusion_matrix(y_test, y_pred)
        }
    
    def save_model(self, filepath):
        """Save trained model to disk"""
        joblib.dump(self.model, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load trained model from disk"""
        self.model = joblib.load(filepath)
        print(f"Model loaded from {filepath}")
    
    def get_feature_importance(self, feature_names=None):
        """Get feature importance scores"""
        if self.feature_importance is None:
            print("Model not trained yet!")
            return None
        
        importance_df = pd.DataFrame({
            'feature': feature_names if feature_names else range(len(self.feature_importance)),
            'importance': self.feature_importance
        }).sort_values('importance', ascending=False)
        
        return importance_df


import pandas as pd
