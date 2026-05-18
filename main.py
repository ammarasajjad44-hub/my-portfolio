"""
Customer Churn Prediction and Recommendation System
Main Application File

This system predicts customer churn probability and provides
actionable recommendations to improve customer retention.
"""

import os
import sys
import pandas as pd
from src.preprocessing import DataPreprocessor
from src.model_training import ChurnPredictor
from src.recommendations import RecommendationEngine
from src.visualization import Visualizer


def main():
    print("="*70)
    print("CUSTOMER CHURN PREDICTION AND RECOMMENDATION SYSTEM")
    print("="*70)
    
    # Configuration
    DATA_PATH = 'data/customer_data.csv'  # Update with your dataset
    MODEL_PATH = 'models/churn_predictor.pkl'
    TARGET_COLUMN = 'Churn'  # Update based on your dataset
    
    # Check if data file exists
    if not os.path.exists(DATA_PATH):
        print(f"\nError: Data file '{DATA_PATH}' not found!")
        print("Please place your customer dataset (CSV format) in the 'data' folder.")
        print("\nExpected columns should include customer features and a target column for churn.")
        return
    
    try:
        # Step 1: Data Preprocessing
        print("\n[STEP 1] DATA PREPROCESSING")
        print("-" * 70)
        preprocessor = DataPreprocessor()
        X_train, X_test, y_train, y_test = preprocessor.preprocess(
            DATA_PATH, 
            target_col=TARGET_COLUMN,
            test_size=0.2,
            random_state=42
        )
        
        if X_train is None:
            return
        
        # Step 2: Model Training
        print("\n[STEP 2] MODEL TRAINING")
        print("-" * 70)
        predictor = ChurnPredictor(n_estimators=100, random_state=42)
        predictor.train(X_train, y_train)
        
        # Step 3: Model Evaluation
        print("\n[STEP 3] MODEL EVALUATION")
        print("-" * 70)
        metrics = predictor.evaluate(X_test, y_test)
        
        # Step 4: Save Model
        print("\n[STEP 4] SAVING MODEL")
        print("-" * 70)
        os.makedirs('models', exist_ok=True)
        predictor.save_model(MODEL_PATH)
        
        # Step 5: Generate Predictions and Recommendations
        print("\n[STEP 5] GENERATING PREDICTIONS AND RECOMMENDATIONS")
        print("-" * 70)
        y_pred_proba = predictor.predict_proba(X_test)[:, 1]
        
        recommendation_engine = RecommendationEngine()
        customer_ids = [f"CUST_{i:05d}" for i in range(len(y_pred_proba))]
        recommendations_df = recommendation_engine.generate_bulk_recommendations(
            customer_ids, 
            y_pred_proba
        )
        
        # Step 6: Export Results
        print("\n[STEP 6] EXPORTING RESULTS")
        print("-" * 70)
        os.makedirs('results', exist_ok=True)
        recommendations_df.to_csv('results/customer_recommendations.csv', index=False)
        print("Recommendations saved to 'results/customer_recommendations.csv'")
        
        # Step 7: Risk Summary
        print("\n[STEP 7] RISK ANALYSIS SUMMARY")
        print("-" * 70)
        high_risk = recommendation_engine.get_priority_customers(recommendations_df, 'high')
        medium_risk = recommendation_engine.get_priority_customers(recommendations_df, 'medium')
        low_risk = recommendation_engine.get_priority_customers(recommendations_df, 'low')
        
        print(f"High Risk Customers:   {len(high_risk)} ({len(high_risk)/len(recommendations_df)*100:.1f}%)")
        print(f"Medium Risk Customers: {len(medium_risk)} ({len(medium_risk)/len(recommendations_df)*100:.1f}%)")
        print(f"Low Risk Customers:    {len(low_risk)} ({len(low_risk)/len(recommendations_df)*100:.1f}%)")
        
        # Step 8: Feature Importance
        print("\n[STEP 8] TOP IMPORTANT FEATURES")
        print("-" * 70)
        feature_names = [f"Feature_{i}" for i in range(X_train.shape[1])]
        importance_df = predictor.get_feature_importance(feature_names)
        print(importance_df.head(10))
        
        # Step 9: Visualization (Optional - uncomment to enable)
        print("\n[STEP 9] GENERATING VISUALIZATIONS")
        print("-" * 70)
        visualizer = Visualizer()
        
        # Uncomment the following lines to generate visualizations
        # visualizer.plot_feature_importance(importance_df, top_n=15, 
        #                                   save_path='results/feature_importance.png')
        # visualizer.plot_risk_distribution(recommendations_df,
        #                                  save_path='results/risk_distribution.png')
        # visualizer.plot_confusion_matrix(metrics['confusion_matrix'],
        #                                 save_path='results/confusion_matrix.png')
        # visualizer.plot_churn_probability_distribution(y_pred_proba,
        #                                               save_path='results/churn_probability_dist.png')
        
        print("\n" + "="*70)
        print("SYSTEM EXECUTION COMPLETED SUCCESSFULLY!")
        print("="*70)
        print("\nOutput Files Generated:")
        print("  - models/churn_predictor.pkl (trained model)")
        print("  - results/customer_recommendations.csv (recommendations)")
        
    except Exception as e:
        print(f"\nError during execution: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
