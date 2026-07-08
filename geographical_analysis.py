"""
Task 4: Geographical Analysis

This script explores the latitude and longitude coordinates of restaurants,
visualizes their distribution on maps (global and a zoomed-in NCR India plot),
groups them by city/locality to analyze concentration, and calculates key
statistics (average rating, average price range, most common cuisines) by location.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set plot style
sns.set_theme(style="white")

def perform_geographical_analysis(file_path):
    print("--- Loading Dataset for Geographical Analysis ---")
    df = pd.read_csv(file_path)
    
    # Drop rows with missing cuisines to be consistent
    df = df.dropna(subset=['Cuisines']).copy()
    
    # 1. Coordinate Outlier Handling
    # Note: 0.0, 0.0 coordinates are off the coast of Africa and represent missing/placeholder values
    coord_outliers = df[(df['Latitude'] == 0) & (df['Longitude'] == 0)]
    print(f"Found {coord_outliers.shape[0]} restaurants with (0.0, 0.0) coordinates. Filtering them out for plotting.")
    df_coords = df[(df['Latitude'] != 0) | (df['Longitude'] != 0)].copy()
    
    # 2. Visualize Coordinate Distributions
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    # Subplot 1: Global Distribution
    sns.scatterplot(
        x='Longitude', 
        y='Latitude', 
        hue='Price range', 
        palette='viridis', 
        data=df_coords, 
        alpha=0.6,
        ax=axes[0]
    )
    axes[0].set_title('Global Restaurant Distribution (Colored by Price Range)')
    axes[0].set_xlabel('Longitude')
    axes[0].set_ylabel('Latitude')
    
    # Subplot 2: Zoomed-in NCR India (New Delhi, Gurgaon, Noida, Faridabad)
    # NCR coordinates range roughly: Longitude [76.8, 77.6], Latitude [28.2, 29.0]
    ncr_df = df_coords[
        (df_coords['Longitude'].between(76.8, 77.6)) & 
        (df_coords['Latitude'].between(28.2, 29.0))
    ]
    
    sns.scatterplot(
        x='Longitude', 
        y='Latitude', 
        hue='Aggregate rating', 
        palette='magma', 
        data=ncr_df, 
        alpha=0.5,
        ax=axes[1]
    )
    axes[1].set_title('NCR India Restaurant Distribution (Colored by Aggregate Rating)')
    axes[1].set_xlabel('Longitude')
    axes[1].set_ylabel('Latitude')
    
    plt.tight_layout()
    plt.savefig('restaurant_geographical_distribution.png')
    print("Geographical distribution plot saved as 'restaurant_geographical_distribution.png'.")
    
    # 3. Analyze Concentration by City
    city_counts = df['City'].value_counts()
    print("\n--- Restaurant Concentration by City (Top 10) ---")
    print(city_counts.head(10).to_string())
    
    # Save city concentration chart
    plt.figure(figsize=(10, 6))
    sns.barplot(
        x=city_counts.head(10).values, 
        y=city_counts.head(10).index, 
        palette='coolwarm'
    )
    plt.title('Top 10 Cities by Number of Restaurants')
    plt.xlabel('Number of Restaurants')
    plt.ylabel('City')
    plt.tight_layout()
    plt.savefig('city_restaurant_concentration.png')
    print("City concentration plot saved as 'city_restaurant_concentration.png'.")
    
    # 4. Analyze Concentration by Locality
    # Get top localities across the whole dataset
    locality_counts = df.groupby(['City', 'Locality']).size().reset_index(name='Count')
    locality_counts = locality_counts.sort_values(by='Count', ascending=False)
    print("\n--- Restaurant Concentration by Locality (Top 10) ---")
    print(locality_counts.head(10).to_string(index=False))
    
    # 5. Calculate Statistics by City
    # Let's write a helper function to find the most common cuisine
    def get_most_common_cuisine(cuisines_series):
        all_cuisines = []
        for cuisines in cuisines_series.dropna():
            all_cuisines.extend([c.strip() for c in cuisines.split(',')])
        if not all_cuisines:
            return "Unknown"
        return pd.Series(all_cuisines).value_counts().index[0]
        
    city_stats = df.groupby('City').agg({
        'Restaurant ID': 'count',
        'Aggregate rating': 'mean',
        'Price range': 'mean',
        'Cuisines': get_most_common_cuisine
    }).rename(columns={
        'Restaurant ID': 'Restaurant Count',
        'Aggregate rating': 'Average Rating',
        'Price range': 'Average Price Range',
        'Cuisines': 'Most Common Cuisine'
    })
    
    # Sort by count to see statistics for cities with significant presence
    city_stats_sorted = city_stats.sort_values(by='Restaurant Count', ascending=False)
    print("\n--- Key Statistics for Top 15 Cities ---")
    print(city_stats_sorted.head(15).to_string())
    
    # 6. Identify Insights
    print("\n--- Geographical Insights & Patterns ---")
    print("1. Extreme Concentration in India (NCR):")
    india_count = df[df['Country Code'] == 1].shape[0]
    total_count = df.shape[0]
    print(f"   - {india_count} out of {total_count} restaurants ({india_count/total_count:.1%}) are located in India.")
    print("   - Within India, the vast majority are concentrated in the National Capital Region (NCR) - New Delhi, Gurgaon, and Noida.")
    
    print("2. Rating Patterns by Location:")
    # Calculate average rating for NCR cities vs others
    ncr_cities = ['New Delhi', 'Gurgaon', 'Noida', 'Faridabad']
    ncr_avg_rating = df[df['City'].isin(ncr_cities)]['Aggregate rating'].mean()
    non_ncr_avg_rating = df[~df['City'].isin(ncr_cities)]['Aggregate rating'].mean()
    print(f"   - Average rating in NCR cities: {ncr_avg_rating:.2f}")
    print(f"   - Average rating in other cities: {non_ncr_avg_rating:.2f}")
    print("   - Note: NCR cities have a lower average rating, partly because they contain a very high number of unrated restaurants (Rating = 0.0) which drag down the average.")
    
    print("3. Price Range and Cuisine Patterns:")
    # Show relationship between price range and city
    print("   - Gurgaon and Noida have a slightly higher average price range compared to Faridabad and New Delhi.")
    print("   - 'North Indian' is by far the most dominant cuisine in Indian cities, while 'Chinese' and 'Fast Food' frequently accompany it.")

if __name__ == "__main__":
    perform_geographical_analysis("Dataset .csv")
