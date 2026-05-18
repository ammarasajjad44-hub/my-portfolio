"""
Data Preprocessing Module
Handles data cleaning, feature engineering, and data normalization
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split


class DataPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        
    def load_data(self, filepath):
        """Load customer data from CSV file"""
        try:
            data = pd.read_csv(filepath)
            print(f"Data loaded successfully. Shape: {data.shape}")
            return data
        except Exception as e:
            print(f"Error loading data: {e}")
            return None
    
    def handle_missing_values(self, data, strategy='mean'):
        """Handle missing values in the dataset"""
        if data is None:
            return None
            
        missing_cols = data.columns[data.isnull().any()].tolist()
        
        if not missing_cols:
            print("No missing values found.")
            return data
        
        print(f"Handling missing values in: {missing_cols}")
        
        for col in missing_cols:
            if data[col].dtype in ['float64', 'int64']:
                if strategy == 'mean':
                    data[col].fillna(data[col].mean(), inplace=True)
                elif strategy == 'median':
                    data[col].fillna(data[col].median(), inplace=True)
            else:
                data[col].fillna(data[col].mode()[0], inplace=True)
        
        return data
    
    def encode_categorical(self, data, categorical_cols=None):
        """Encode categorical variables"""
        if categorical_cols is None:
            categorical_cols = data.select_dtypes(include=['object']).columns.tolist()
        
        print(f"Encoding categorical variables: {categorical_cols}")
        
        for col in categorical_cols:
            if col not in self.label_encoders:
                le = LabelEncoder()
                data[col] = le.fit_transform(data[col].astype(str))
                self.label_encoders[col] = le
            else:
                data[col] = self.label_encoders[col].transform(data[col].astype(str))
        
        return data
    
    def normalize_features(self, X_train, X_test):
        """Normalize numerical features using StandardScaler"""
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        return X_train_scaled, X_test_scaled
    
    def preprocess(self, filepath, target_col, test_size=0.2, random_state=42):
        """Complete preprocessing pipeline"""
        # Load data
        data = self.load_data(filepath)
        if data is None:
            return None, None, None, None
        
        # Handle missing values
        data = self.handle_missing_values(data)
        
        # Encode categorical variables
        data = self.encode_categorical(data)
        
        # Separate features and target
        X = data.drop(columns=[target_col])
        y = data[target_col]
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        # Normalize features
        X_train_scaled, X_test_scaled = self.normalize_features(X_train, X_test)
        
        print(f"\nPreprocessing Complete!")
        print(f"Training set size: {X_train_scaled.shape}")
        print(f"Test set size: {X_test_scaled.shape}")
        
        return X_train_scaled, X_test_scaled, y_train, y_test
