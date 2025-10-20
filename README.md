# Credit Scoring Model

A comprehensive machine learning pipeline for credit score classification using multiple algorithms to predict credit ratings (Good, Standard, Poor).

## Overview

This project implements an end-to-end credit scoring system that processes customer financial data and predicts credit scores using various machine learning models. The pipeline includes data exploration, preprocessing, feature engineering, model training, and evaluation.

## Dataset

- **Training Data**: 100,000 records with 28 features
- **Test Data**: 50,000 records with 27 features
- **Target Variable**: Credit_Score (Good, Standard, Poor)

### Key Features

**Numeric Features:**
- Monthly_Inhand_Salary
- Num_Bank_Accounts
- Num_Credit_Card
- Interest_Rate
- Delay_from_due_date
- Num_Credit_Inquiries
- Credit_Utilization_Ratio
- Total_EMI_per_month

**Categorical Features:**
- Month
- Age
- Occupation
- Credit_Mix
- Payment_of_Min_Amount
- Payment_Behaviour
- And more...

## Project Structure

```
Credit/
├── credit_scoring.ipynb          # Main Jupyter notebook with complete pipeline
├── train.csv                     # Training dataset
├── test.csv                      # Test dataset
├── credit_score_predictions.csv  # Output predictions
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

1. Clone or download this repository

2. Install required packages:
```bash
pip install -r requirements.txt
```

3. Launch Jupyter Notebook:
```bash
jupyter notebook
```

4. Open `credit_scoring.ipynb`

## Pipeline Steps

### Step 1: Data Loading & Exploration
- Loads training and test datasets
- Displays dataset overview and statistics
- Identifies missing values
- Analyzes target variable distribution

### Step 2: Exploratory Data Analysis (EDA)
- Visualizes target variable distribution
- Creates correlation heatmap for numeric features
- Analyzes missing values patterns
- Shows data type distribution

### Step 3: Data Cleaning & Preprocessing
- Handles missing values:
  - Numeric features: Median imputation
  - Categorical features: Mode imputation
- Converts mixed-type columns to uniform format
- Encodes categorical variables using LabelEncoder
- Separates ID columns from features

### Step 4: Feature Engineering
- Standardizes numeric features using StandardScaler
- Creates interaction features from top correlated variables
- Handles outliers using IQR method (3x IQR cap)
- Generates ratio features for better predictions

### Step 5: Model Training
Trains 8 different machine learning algorithms:
- **Logistic Regression**: Linear baseline model
- **Decision Tree**: Non-linear tree-based model
- **Random Forest**: Ensemble of decision trees
- **Gradient Boosting**: Sequential boosting algorithm
- **XGBoost**: Optimized gradient boosting
- **LightGBM**: Fast gradient boosting framework
- **K-Nearest Neighbors**: Instance-based learning
- **Naive Bayes**: Probabilistic classifier

### Step 6: Model Evaluation & Comparison
- Calculates performance metrics:
  - Accuracy
  - Precision
  - Recall
  - F1-Score
- Creates visualization comparisons:
  - Model accuracy comparison
  - F1-Score rankings
  - Training time analysis
  - Precision vs Recall trade-off
- Automatically selects best performing model

### Step 7: Predictions & Output
- Generates predictions on test set using best model
- Converts encoded predictions back to original labels
- Creates submission file with predictions
- Provides comprehensive summary

## Usage

### Running the Complete Pipeline

1. Open `credit_scoring.ipynb` in Jupyter Notebook

2. Run all cells sequentially (Cell > Run All)

3. The pipeline will:
   - Load and analyze your data
   - Preprocess and engineer features
   - Train 8 different models
   - Compare their performance
   - Generate predictions automatically

4. Check the output file `credit_score_predictions.csv` for final predictions

### Running Individual Steps

You can also run cells individually to:
- Experiment with different preprocessing techniques
- Add new features
- Try different models or hyperparameters
- Customize visualizations

## Output Files

- **credit_score_predictions.csv**: Contains predicted credit scores for test data
  - Columns: ID, Customer_ID, Credit_Score (predicted)

## Model Performance

The pipeline automatically selects the best performing model based on F1-Score. Typical results:

- **Best Models**: Usually Random Forest, XGBoost, or LightGBM
- **Expected Accuracy**: 70-85% depending on data quality
- **Training Time**: 1-30 seconds per model (varies by algorithm)



### Adding New Features

Edit Step 4 (Feature Engineering) to add domain-specific features:
```python
# Example: Debt-to-Income ratio
X_train_fe['debt_to_income'] = X_train['Outstanding_Debt'] / X_train['Annual_Income']
X_test_fe['debt_to_income'] = X_test['Outstanding_Debt'] / X_test['Annual_Income']
```

### Trying New Models

Add new models in Step 5:
```python
from sklearn.ensemble import AdaBoostClassifier

models['AdaBoost'] = AdaBoostClassifier(n_estimators=100, random_state=42)
```

### Hyperparameter Tuning

Use GridSearchCV or RandomizedSearchCV for optimization:
```python
from sklearn.model_selection import GridSearchCV

param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [5, 10, 15]
}

grid_search = GridSearchCV(RandomForestClassifier(), param_grid, cv=5)
grid_search.fit(X_train, y_train)
```

## Troubleshooting

### Common Issues

**Error: Mixed data types in categorical columns**
- Fixed by converting all categorical columns to strings before encoding
- Already handled in Step 3

**Memory Error with large datasets**
- Reduce the number of models trained
- Use a smaller subset of data for initial testing

**Poor model performance**
- Check for data leakage
- Try additional feature engineering
- Experiment with different hyperparameters
- Consider handling class imbalance

## Requirements

See `requirements.txt` for full list of dependencies:
- pandas >= 2.1.4
- numpy >= 1.26.2
- scikit-learn >= 1.3.2
- xgboost >= 2.0.3
- lightgbm >= 4.1.0
- matplotlib >= 3.8.2
- seaborn >= 0.13.0
- jupyter >= 1.0.0

## Performance Metrics

### Evaluation Metrics Explained

- **Accuracy**: Overall correctness of predictions
- **Precision**: Of all positive predictions, how many were correct
- **Recall**: Of all actual positives, how many were identified
- **F1-Score**: Harmonic mean of precision and recall (best overall metric)

### Understanding Credit Scores

- **Good**: Low risk customers (best credit worthiness)
- **Standard**: Medium risk customers (average credit worthiness)
- **Poor**: High risk customers (poor credit worthiness)

## Future Improvements

- [ ] Add SHAP values for model interpretability
- [ ] Implement cross-validation for more robust evaluation
- [ ] Add hyperparameter tuning with GridSearchCV
- [ ] Create ensemble of top 3 models
- [ ] Add feature importance analysis
- [ ] Implement SMOTE for handling class imbalance
- [ ] Create web interface using Streamlit
- [ ] Add model persistence (save/load trained models)

## License

This project is open source and available for educational purposes.

## Author

Created as a machine learning practice project for credit scoring classification.

## Acknowledgments

- Dataset: Credit Score Classification dataset
- Libraries: scikit-learn, XGBoost, LightGBM, pandas, matplotlib, seaborn

---

**Note**: This is a practice project. For production credit scoring systems, ensure compliance with financial regulations and fairness standards.
