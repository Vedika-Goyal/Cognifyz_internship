"""
Task 3: Cuisine Classification (Classification Model)

This script preprocesses the dataset, extracts the primary cuisine as the target,
groups minority cuisines into an 'Other' category, trains Logistic Regression 
and Random Forest Classifier models, and evaluates their performance.
It also includes an analysis of class imbalance and performance across different cuisines.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Set plot style
sns.set_theme(style="whitegrid")

def preprocess_for_classification(file_path):
    print("--- Preprocessing for Cuisine Classification ---")
    df = pd.read_csv(file_path)
    
    # Drop rows with missing cuisines
    df = df.dropna(subset=['Cuisines']).copy()
    
    # 1. Define target class: extract the primary cuisine (first in the list)
    df['Primary_Cuisine'] = df['Cuisines'].apply(lambda x: x.split(',')[0].strip())
    
    # Identify top 10 primary cuisines
    top_10_cuisines = df['Primary_Cuisine'].value_counts().head(10).index.tolist()
    print("\nTop 10 primary cuisines in dataset:")
    print(df['Primary_Cuisine'].value_counts().head(10))
    
    # Map other cuisines to 'Other' to handle extreme imbalance and rare classes
    df['Cuisine_Class'] = df['Primary_Cuisine'].apply(lambda x: x if x in top_10_cuisines else 'Other')
    print(f"\nTarget classes distribution after grouping:")
    print(df['Cuisine_Class'].value_counts())
    
    # 2. Binary Encode Yes/No variables
    binary_cols = ['Has Table booking', 'Has Online delivery', 'Is delivering now']
    for col in binary_cols:
        df[col] = df[col].map({'Yes': 1, 'No': 0})
        
    # 3. One-hot encode City for top 5 cities
    top_5_cities = ['New Delhi', 'Gurgaon', 'Noida', 'Faridabad', 'Ghaziabad']
    for city in top_5_cities:
        col_name = f"City_{city.replace(' ', '_')}"
        df[col_name] = df['City'].apply(lambda x: 1 if x == city else 0)
        
    # 4. Select features and target
    features = [
        'Country Code', 'Longitude', 'Latitude', 'Average Cost for two',
        'Has Table booking', 'Has Online delivery', 'Is delivering now',
        'Price range', 'Aggregate rating', 'Votes'
    ]
    # Add top 5 cities one-hot columns
    features += [f"City_{c.replace(' ', '_')}" for c in top_5_cities]
    
    X = df[features]
    y = df['Cuisine_Class']
    
    return X, y

def train_and_evaluate_classifier(X, y):
    print("\n--- Splitting Data into Train & Test Sets (80/20 with Stratification) ---")
    # Stratify by target y to ensure equal class proportions in train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")
    
    # Standardize features (highly recommended for Logistic Regression)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Initialize Classifiers
    # Use max_iter=2000 for Logistic Regression convergence
    log_reg = LogisticRegression(max_iter=2000, random_state=42)
    rf_clf = RandomForestClassifier(n_estimators=100, max_depth=12, random_state=42)
    
    # 1. Logistic Regression
    print("\nTraining Logistic Regression...")
    log_reg.fit(X_train_scaled, y_train)
    y_pred_lr = log_reg.predict(X_test_scaled)
    acc_lr = accuracy_score(y_test, y_pred_lr)
    print(f"Logistic Regression Accuracy: {acc_lr:.4f}")
    
    # 2. Random Forest
    print("Training Random Forest Classifier...")
    rf_clf.fit(X_train, y_train) # Random Forest doesn't require feature scaling
    y_pred_rf = rf_clf.predict(X_test)
    acc_rf = accuracy_score(y_test, y_pred_rf)
    print(f"Random Forest Classifier Accuracy: {acc_rf:.4f}")
    
    # Choose best model for detailed report (usually Random Forest)
    best_model_name = "Random Forest" if acc_rf >= acc_lr else "Logistic Regression"
    best_y_pred = y_pred_rf if acc_rf >= acc_lr else y_pred_lr
    
    print(f"\n--- Detailed Classification Report (Best Model: {best_model_name}) ---")
    print(classification_report(y_test, best_y_pred))
    
    # Generate and Save Confusion Matrix Heatmap
    cm = confusion_matrix(y_test, best_y_pred)
    classes = sorted(y.unique())
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues', 
        xticklabels=classes, yticklabels=classes
    )
    plt.title(f'Confusion Matrix - {best_model_name} Cuisine Classification')
    plt.ylabel('True Cuisine')
    plt.xlabel('Predicted Cuisine')
    plt.tight_layout()
    plt.savefig('cuisine_classification_confusion_matrix.png')
    print("Confusion matrix heatmap saved as 'cuisine_classification_confusion_matrix.png'.")
    
    analyze_biases(y_test, best_y_pred, classes)

def analyze_biases(y_test, y_pred, classes):
    print("\n--- Analysis of Performance & Challenges ---")
    # Identify which cuisines are easily misclassified
    cm = confusion_matrix(y_test, y_pred)
    row_sums = cm.sum(axis=1)
    
    # Calculate accuracy per class
    print("\nAccuracy per cuisine class:")
    for idx, name in enumerate(classes):
        class_acc = cm[idx, idx] / row_sums[idx] if row_sums[idx] > 0 else 0
        print(f"  {name:15}: {class_acc:.2%} (Total cases in test set: {row_sums[idx]})")
        
    print("\nKey Insights:")
    print("1. Class Imbalance: 'North Indian' and 'Other' dominate the dataset. This biases the model towards predicting these classes, leading to high recall but potentially lower precision for minor classes.")
    print("2. Shared Characteristics: Cuisines like 'Mithai' (Indian sweets), 'Fast Food', and 'Street Food' have overlapping feature distributions (e.g. low price range, local coordinates, no table booking), which makes them harder to distinguish purely from geographical and price data.")
    print("3. Feature Limits: Without text menus or restaurant descriptions, classifying specific cuisines (like 'Chinese' vs. 'Italian') is highly challenging because their location and price features can be identical.")

if __name__ == "__main__":
    X, y = preprocess_for_classification("Dataset .csv")
    train_and_evaluate_classifier(X, y)
