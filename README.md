# Customer Churn Prediction and Recommendation System

## Project Overview

This is a machine learning-based system designed to predict customer churn and provide actionable recommendations to improve customer retention. The system analyzes customer behavior, applies predictive modeling, and offers intelligent strategies to reduce churn risk.

## Key Features

✅ **Churn Prediction** - Uses Random Forest Classifier to predict customer churn probability  
✅ **Risk Classification** - Categorizes customers into Low, Medium, and High risk levels  
✅ **Smart Recommendations** - Provides personalized strategies for customer retention  
✅ **Feature Analysis** - Identifies the most important features affecting churn  
✅ **Data Visualization** - Generates insights through charts and graphs  
✅ **Comprehensive Reporting** - Exports detailed customer risk analysis  

## Technologies Used

- **Python 3.8+**
- **Machine Learning**: scikit-learn (Random Forest Classifier)
- **Data Processing**: pandas, numpy
- **Visualization**: matplotlib, seaborn
- **Model Persistence**: joblib

## Project Structure

```
my-portfolio/
├── data/                    # Customer dataset (CSV)
├── models/                  # Trained model files
├── src/                     # Source code modules
│   ├── preprocessing.py     # Data cleaning and feature engineering
│   ├── model_training.py    # Model training and evaluation
│   ├── recommendations.py   # Recommendation engine
│   └── visualization.py     # Data visualization utilities
├── results/                 # Output files and reports
├── main.py                  # Main application entry point
├── requirements.txt         # Python dependencies
└── README.md               # Project documentation
```

## Installation

### 1. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare Your Dataset

Place your customer dataset (CSV format) in the `data/` folder with the following structure:

```
data/customer_data.csv
```

**Expected columns** should include:
- Customer demographic information (age, tenure, etc.)
- Account information (monthly charges, total charges, etc.)
- Service usage data
- **Target column**: Binary churn indicator (0 = No Churn, 1 = Churn)

### 3. Update Configuration

Edit `main.py` and update these variables:
- `DATA_PATH`: Path to your dataset
- `TARGET_COLUMN`: Name of the churn column in your dataset

## Usage

### Run the Complete Pipeline

```bash
python main.py
```

This will execute:
1. **Data Preprocessing** - Handle missing values, encode categorical variables, normalize features
2. **Model Training** - Train Random Forest Classifier
3. **Model Evaluation** - Calculate accuracy, precision, recall, F1-score, ROC-AUC
4. **Predictions** - Generate churn predictions for all customers
5. **Recommendations** - Create personalized retention strategies
6. **Export Results** - Save recommendations to CSV file

### Output Files

After successful execution, you'll find:

- **`models/churn_predictor.pkl`** - Trained model for future predictions
- **`results/customer_recommendations.csv`** - Customer-wise risk levels and recommendations

## Model Performance Metrics

The system evaluates performance using:

- **Accuracy** - Overall prediction correctness
- **Precision** - True positive rate among predicted positives
- **Recall** - Proportion of actual positives correctly identified
- **F1-Score** - Harmonic mean of precision and recall
- **ROC-AUC** - Area under the ROC curve

## Recommendation Engine

The system provides three-tier recommendations based on churn probability:

### High Risk (Churn Probability ≥ 70%)
- Personalized discount offers
- Premium support access
- Loyalty bonus points
- Account manager follow-up

### Medium Risk (40% ≤ Churn Probability < 70%)
- Standard discount offers
- Service improvement suggestions
- Limited-time promotions
- Product training sessions

### Low Risk (Churn Probability < 40%)
- Regular communication
- Newsletter subscriptions
- Seasonal offers
- Product tips and tricks

## Feature Importance

The system identifies which customer characteristics most strongly influence churn decisions. Top important features help focus retention efforts on key factors.

## Applications

This system can be applied in various industries:

- 🏦 **Banking** - Predict customer account closures
- 🏥 **Insurance** - Identify policy cancellation risks
- 📱 **Telecommunications** - Reduce service cancellations
- 💳 **Credit Cards** - Prevent card deactivations
- 🎮 **Entertainment** - Improve subscription retention
- 🛍️ **E-commerce** - Enhance customer loyalty

## Example Workflow

```python
from src.preprocessing import DataPreprocessor
from src.model_training import ChurnPredictor
from src.recommendations import RecommendationEngine

# Load and preprocess data
preprocessor = DataPreprocessor()
X_train, X_test, y_train, y_test = preprocessor.preprocess('data/customer_data.csv', 'Churn')

# Train model
predictor = ChurnPredictor()
predictor.train(X_train, y_train)

# Make predictions
churn_probs = predictor.predict_proba(X_test)[:, 1]

# Generate recommendations
engine = RecommendationEngine()
recommendations = engine.generate_bulk_recommendations(customer_ids, churn_probs)
```

## Configuration and Customization

### Model Parameters

Edit `src/model_training.py` to adjust:
- `n_estimators` - Number of trees in the forest
- `max_depth` - Maximum tree depth
- `min_samples_split` - Minimum samples required to split
- `min_samples_leaf` - Minimum samples in leaf nodes

### Preprocessing Parameters

Edit `src/preprocessing.py` to modify:
- `test_size` - Train-test split ratio
- Categorical encoding strategy
- Feature normalization method

### Risk Thresholds

Edit `src/recommendations.py` to customize:
- High/Medium/Low risk probability thresholds
- Recommendation strategies
- Recommended actions

## Visualization Features

Uncomment visualization functions in `main.py` to generate:

- Feature importance bar charts
- Risk distribution pie/bar charts
- Confusion matrix heatmaps
- Churn probability distribution histograms

## Future Enhancements

- 🔄 Implement cross-validation for better model evaluation
- 🧠 Explore advanced algorithms (XGBoost, LightGBM)
- 📊 Add interactive dashboard using Streamlit/Flask
- 🔍 Implement SHAP values for model explainability
- 📈 Add time-series analysis for trend prediction
- 🎯 Develop A/B testing framework for recommendation effectiveness

## Contributing

Feel free to fork this project and submit pull requests for improvements!

## License

This project is open source and available under the MIT License.

## Contact & Support

For questions or suggestions, please open an issue in the repository.

---

**Created for Final Year Project - Customer Churn Prediction and Recommendation System**
