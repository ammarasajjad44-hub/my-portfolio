"""
Visualization Module
Creates visualizations for data analysis and model insights
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np


class Visualizer:
    def __init__(self, style='seaborn-v0_8-darkgrid'):
        sns.set_style(style)
        plt.rcParams['figure.figsize'] = (12, 6)
    
    def plot_feature_importance(self, feature_importance_df, top_n=15, save_path=None):
        """Plot top N important features"""
        top_features = feature_importance_df.head(top_n)
        
        plt.figure(figsize=(10, 6))
        plt.barh(top_features['feature'], top_features['importance'], color='steelblue')
        plt.xlabel('Importance Score')
        plt.ylabel('Features')
        plt.title(f'Top {top_n} Feature Importance for Churn Prediction')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_churn_distribution(self, churn_data, save_path=None):
        """Plot churn distribution"""
        plt.figure(figsize=(8, 5))
        churn_counts = churn_data.value_counts()
        colors = ['#2ecc71', '#e74c3c']
        plt.bar(['No Churn', 'Churn'], churn_counts.values, color=colors)
        plt.ylabel('Number of Customers')
        plt.title('Customer Churn Distribution')
        plt.grid(axis='y', alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_risk_distribution(self, recommendations_df, save_path=None):
        """Plot risk level distribution"""
        plt.figure(figsize=(8, 5))
        risk_counts = recommendations_df['risk_level'].value_counts()
        colors = ['#e74c3c', '#f39c12', '#2ecc71']
        
        plt.bar(risk_counts.index, risk_counts.values, color=colors[:len(risk_counts)])
        plt.ylabel('Number of Customers')
        plt.title('Customer Risk Level Distribution')
        plt.grid(axis='y', alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_confusion_matrix(self, confusion_matrix_data, save_path=None):
        """Plot confusion matrix heatmap"""
        plt.figure(figsize=(8, 6))
        sns.heatmap(confusion_matrix_data, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['No Churn', 'Churn'],
                    yticklabels=['No Churn', 'Churn'])
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.title('Confusion Matrix')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_churn_probability_distribution(self, churn_probabilities, save_path=None):
        """Plot distribution of churn probabilities"""
        plt.figure(figsize=(10, 5))
        plt.hist(churn_probabilities, bins=30, color='steelblue', edgecolor='black', alpha=0.7)
        plt.axvline(x=0.4, color='orange', linestyle='--', linewidth=2, label='Medium Risk Threshold')
        plt.axvline(x=0.7, color='red', linestyle='--', linewidth=2, label='High Risk Threshold')
        plt.xlabel('Churn Probability')
        plt.ylabel('Frequency')
        plt.title('Distribution of Predicted Churn Probability')
        plt.legend()
        plt.grid(axis='y', alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
