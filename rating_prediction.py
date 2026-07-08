"""
Task 1: Restaurant Rating Prediction (Regression Model)

This script preprocesses the dataset, splits it into training and testing sets,
trains regression algorithms (Linear Regression, Decision Tree, Random Forest),
evaluates their performance using MSE, RMSE, MAE, and R-squared, and analyzes
the most influential features.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Set plot style
sns.set_theme(style="whitegrid")

def load_and_preprocess_data(file_path):
    print("--- Preprocessing Dataset ---")
    df = pd.read_csv(file_path)
    
    # 1. Handle missing values
    # Drop rows where 'Cuisines' is missing (only 9 rows in the entire dataset)
    df = df.dropna(subset=['Cuisines']).copy()
    print(f"Dataset shape after removing missing cuisines: {df.shape}")
    
    # 2. Binary Encode Yes/No variables
    binary_cols = ['Has Table booking', 'Has Online delivery', 'Is delivering now']
    for col in binary_cols:
        df[col] = df[col].map({'Yes': 1, 'No': 0})
        print(f"Encoded '{col}' to binary (Yes -> 1, No -> 0)")
        
    # 3. Feature Engineering with Cuisines
    # Count of cuisines for each restaurant
    df['Cuisine_Count'] = df['Cuisines'].apply(lambda x: len(str(x).split(',')))
    
    # One-hot encode the top 10 most common cuisines
    top_10_cuisines = ['North Indian', 'Chinese', 'Fast Food', 'Mughlai', 'Italian', 
                        'Bakery', 'Continental', 'Cafe', 'Desserts', 'South Indian']
    for cuisine in top_10_cuisines:
        col_name = f"Cuisine_{cuisine.replace(' ', '_')}"
        df[col_name] = df['Cuisines'].apply(lambda x: 1 if cuisine in str(x) else 0)
    print(f"One-hot encoded top 10 cuisines: {top_10_cuisines}")

    # 4. Feature Engineering with Cities
    # One-hot encode the top 5 most common cities to avoid high dimensionality
    top_5_cities = ['New Delhi', 'Gurgaon', 'Noida', 'Faridabad', 'Ghaziabad']
    for city in top_5_cities:
        col_name = f"City_{city.replace(' ', '_')}"
        df[col_name] = df['City'].apply(lambda x: 1 if x == city else 0)
    print(f"One-hot encoded top 5 cities: {top_5_cities}")
    
    # 5. Define Feature (X) and Target (y) variables
    # Exclude identifiers (Restaurant ID, Restaurant Name, Address, Locality Verbose, Locality)
    # Exclude categorical columns that were encoded (City, Cuisines, Currency)
    # Exclude Switch to order menu (only has 'No', no variance)
    # CRITICAL: Exclude 'Rating color' and 'Rating text' to prevent target leakage!
    features = [
        'Country Code', 'Longitude', 'Latitude', 'Average Cost for two',
        'Has Table booking', 'Has Online delivery', 'Is delivering now',
        'Price range', 'Votes', 'Cuisine_Count'
    ]
    # Add our one-hot encoded columns
    features += [f"Cuisine_{c.replace(' ', '_')}" for c in top_10_cuisines]
    features += [f"City_{c.replace(' ', '_')}" for c in top_5_cities]
    
    X = df[features]
    y = df['Aggregate rating']
    
    print("\nSelected features for modeling:")
    print(list(X.columns))
    
    return X, y

def train_and_evaluate(X, y):
    print("\n--- Splitting Data into Train & Test Sets (80/20) ---")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Train set size: {X_train.shape[0]}")
    print(f"Test set size: {X_test.shape[0]}")
    
    # Initialize models
    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree Regressor": DecisionTreeRegressor(max_depth=6, random_state=42),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42)
    }
    
    results = {}
    
    print("\n--- Training and Evaluating Models ---")
    for name, model in models.items():
        # Train
        model.fit(X_train, y_train)
        
        # Predict
        y_pred = model.predict(X_test)
        
        # Evaluate
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        results[name] = {
            "Model": model,
            "MSE": mse,
            "RMSE": rmse,
            "MAE": mae,
            "R2": r2
        }
        
        print(f"\n{name} Performance:")
        print(f"  Mean Squared Error (MSE): {mse:.4f}")
        print(f"  Root Mean Squared Error (RMSE): {rmse:.4f}")
        print(f"  Mean Absolute Error (MAE): {mae:.4f}")
        print(f"  R-squared (R2): {r2:.4f}")
        
    return X_train.columns, results

def analyze_feature_importance(feature_names, results):
    print("\n--- Analyzing Feature Importance ---")
    
    # 1. Linear Regression Coefficients
    lr_model = results["Linear Regression"]["Model"]
    lr_coefs = pd.DataFrame({
        'Feature': feature_names,
        'Coefficient': lr_model.coef_
    }).sort_values(by='Coefficient', key=abs, ascending=False)
    
    print("\nLinear Regression - Top 10 Coefficients (by absolute value):")
    print(lr_coefs.head(10).to_string(index=False))
    
    # 2. Random Forest Feature Importances
    rf_model = results["Random Forest Regressor"]["Model"]
    rf_importances = pd.DataFrame({
        'Feature': feature_names,
        'Importance': rf_model.feature_importances_
    }).sort_values(by='Importance', ascending=False)
    
    print("\nRandom Forest Regressor - Feature Importances:")
    print(rf_importances.head(10).to_string(index=False))
    
    # Plotting Random Forest Feature Importances
    plt.figure(figsize=(10, 6))
    sns.barplot(
        x='Importance', 
        y='Feature', 
        data=rf_importances.head(12), 
        palette='viridis'
    )
    plt.title('Top 12 Most Influential Features (Random Forest Regressor)')
    plt.xlabel('Importance Score')
    plt.ylabel('Feature')
    plt.tight_layout()
    plt.savefig('rating_prediction_feature_importances.png')
    print("\nFeature importance plot saved as 'rating_prediction_feature_importances.png'.")

if __name__ == "__main__":
    X, y = load_and_preprocess_data("Dataset .csv")
    feature_names, results = train_and_evaluate(X, y)
    analyze_feature_importance(feature_names, results)
