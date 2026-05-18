"""
Recommendation Engine Module
Provides personalized recommendations to reduce customer churn
"""

import pandas as pd


class RecommendationEngine:
    def __init__(self):
        self.recommendations_db = {
            'high': {
                'strategies': ['Personalized discount offer', 'Premium support access', 'Loyalty bonus points'],
                'actions': ['Schedule call with account manager', 'Offer product upgrade', 'Exclusive member benefits']
            },
            'medium': {
                'strategies': ['Standard discount offer', 'Service improvement suggestions', 'Feature education'],
                'actions': ['Send engagement email', 'Offer limited-time promotion', 'Product training session']
            },
            'low': {
                'strategies': ['Regular communication', 'Maintain current service level', 'Seasonal offers'],
                'actions': ['Newsletter subscription', 'Product tips and tricks', 'General promotional emails']
            }
        }
    
    def classify_risk_level(self, churn_probability):
        """Classify customer risk level based on churn probability"""
        if churn_probability >= 0.7:
            return 'High', churn_probability
        elif churn_probability >= 0.4:
            return 'Medium', churn_probability
        else:
            return 'Low', churn_probability
    
    def generate_recommendations(self, customer_id, churn_probability, customer_data=None):
        """Generate personalized recommendations for a customer"""
        risk_level, prob = self.classify_risk_level(churn_probability)
        
        recommendations = {
            'customer_id': customer_id,
            'churn_probability': prob,
            'risk_level': risk_level,
            'strategies': self.recommendations_db[risk_level.lower()]['strategies'],
            'recommended_actions': self.recommendations_db[risk_level.lower()]['actions']
        }
        
        return recommendations
    
    def generate_bulk_recommendations(self, customer_ids, churn_probabilities, customer_data=None):
        """Generate recommendations for multiple customers"""
        recommendations_list = []
        
        for customer_id, churn_prob in zip(customer_ids, churn_probabilities):
            rec = self.generate_recommendations(customer_id, churn_prob, customer_data)
            recommendations_list.append(rec)
        
        return pd.DataFrame(recommendations_list)
    
    def get_priority_customers(self, recommendations_df, priority='high'):
        """Get customers with specific risk level (priority='high' for high-risk customers)"""
        return recommendations_df[recommendations_df['risk_level'].str.lower() == priority.lower()]
    
    def export_recommendations(self, recommendations_df, filepath):
        """Export recommendations to CSV file"""
        recommendations_df.to_csv(filepath, index=False)
        print(f"Recommendations exported to {filepath}")
        
        # Print summary
        print("\nRecommendations Summary:")
        print(recommendations_df['risk_level'].value_counts())
