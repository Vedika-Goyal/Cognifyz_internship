"""
Task 2: Restaurant Recommendation System (Content-Based Filtering)

This script builds a content-based filtering recommendation system.
It represents each restaurant as a feature vector based on its cuisines,
price range, table booking, and online delivery status.
Given a user's preferences, it constructs a user profile vector,
calculates Cosine Similarity, and recommends the most similar restaurants.
"""

import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

class RestaurantRecommender:
    def __init__(self, file_path):
        # Load dataset
        self.df = pd.read_csv(file_path)
        # Drop rows with missing cuisines
        self.df = self.df.dropna(subset=['Cuisines']).copy()
        # Reset index to ensure alignment
        self.df = self.df.reset_index(drop=True)
        
        # Standardize binary columns to 0/1
        self.df['Has Table booking'] = self.df['Has Table booking'].map({'Yes': 1, 'No': 0})
        self.df['Has Online delivery'] = self.df['Has Online delivery'].map({'Yes': 1, 'No': 0})
        
        self.prepare_features()

    def prepare_features(self):
        """Extract and encode features for similarity computation."""
        # 1. Parse and extract all unique cuisines, ensuring no duplicates per restaurant
        cuisine_lists = self.df['Cuisines'].apply(lambda x: list(set([c.strip() for c in x.split(',')])))
        self.all_cuisines = sorted(list(set([c for sublist in cuisine_lists for c in sublist])))
        
        # Create binary columns for each cuisine
        cuisine_features = pd.DataFrame(0, index=self.df.index, columns=self.all_cuisines)
        for idx, cuisines in enumerate(cuisine_lists):
            cuisine_features.loc[idx, cuisines] = 1
            
        # 2. One-hot encode Price Range
        price_features = pd.get_dummies(self.df['Price range'], prefix='Price_range').astype(int)
        
        # 3. Combine all features
        # We will use cuisines, price range, table booking, and online delivery
        self.feature_df = pd.concat([
            cuisine_features,
            price_features,
            self.df[['Has Table booking', 'Has Online delivery']]
        ], axis=1)
        
        self.feature_columns = self.feature_df.columns.tolist()
        print(f"Features prepared: {len(self.feature_columns)} total feature dimensions.")
        print(f"  - Cuisines: {len(self.all_cuisines)} dimensions")
        print(f"  - Price Ranges: {price_features.shape[1]} dimensions")
        print(f"  - Services: 2 dimensions")

    def recommend(self, preferences, top_n=5):
        """
        Recommend restaurants based on user preferences.
        
        preferences: dict containing:
            - 'city': str (optional, to filter results to a specific city)
            - 'cuisines': list of str (preferred cuisines)
            - 'price_range': int (1, 2, 3, or 4)
            - 'table_booking': int (1 or 0, optional)
            - 'online_delivery': int (1 or 0, optional)
        """
        # Step 1: Filter by City (if provided)
        target_df = self.df
        target_features = self.feature_df
        
        if 'city' in preferences and preferences['city']:
            city_mask = target_df['City'].str.lower() == preferences['city'].lower()
            if city_mask.sum() == 0:
                print(f"Warning: No restaurants found in city '{preferences['city']}'. Recommending globally.")
            else:
                target_df = target_df[city_mask].reset_index(drop=True)
                target_features = target_features[city_mask].reset_index(drop=True)
        
        if len(target_df) == 0:
            return pd.DataFrame()
            
        # Step 2: Build the User Preference Vector
        user_vector = pd.DataFrame(0.0, index=[0], columns=self.feature_columns)
        
        # Encode preferred cuisines (giving weight to matched cuisines)
        if 'cuisines' in preferences and preferences['cuisines']:
            weight = 1.0
            for cuisine in preferences['cuisines']:
                # Find cuisine ignoring case and whitespace
                matched_cuisines = [c for c in self.all_cuisines if c.lower() == cuisine.strip().lower()]
                if matched_cuisines:
                    user_vector.loc[0, matched_cuisines[0]] = weight
                    
        # Encode preferred price range
        if 'price_range' in preferences and preferences['price_range']:
            price_col = f"Price_range_{preferences['price_range']}"
            if price_col in self.feature_columns:
                user_vector.loc[0, price_col] = 1.0
                
        # Encode table booking & online delivery preferences
        if 'table_booking' in preferences and preferences['table_booking'] is not None:
            user_vector.loc[0, 'Has Table booking'] = float(preferences['table_booking'])
            
        if 'online_delivery' in preferences and preferences['online_delivery'] is not None:
            user_vector.loc[0, 'Has Online delivery'] = float(preferences['online_delivery'])
            
        # Step 3: Compute Cosine Similarity
        similarity_scores = cosine_similarity(target_features.values, user_vector.values).flatten()
        
        # Step 4: Sort and return top recommendations
        rec_df = target_df.copy()
        rec_df['Similarity Score'] = similarity_scores
        
        # Sort primarily by similarity, and secondary by aggregate rating & votes to break ties with quality
        rec_df = rec_df.sort_values(by=['Similarity Score', 'Aggregate rating', 'Votes'], ascending=[False, False, False])
        
        # Return top N columns of interest
        cols_to_return = [
            'Restaurant Name', 'City', 'Locality', 'Cuisines', 
            'Price range', 'Aggregate rating', 'Votes', 
            'Has Table booking', 'Has Online delivery', 'Similarity Score'
        ]
        
        return rec_df[cols_to_return].head(top_n)

# Helper function to print recommendations nicely
def print_recommendations(pref, recommendations):
    print("\n" + "="*50)
    print("User Preferences:")
    print(f"  City:            {pref.get('city', 'Any')}")
    print(f"  Cuisines:        {', '.join(pref.get('cuisines', []))}")
    print(f"  Price Range:     {pref.get('price_range', 'Any')}")
    print(f"  Table Booking:   {'Yes' if pref.get('table_booking')==1 else 'No' if pref.get('table_booking')==0 else 'Any'}")
    print(f"  Online Delivery: {'Yes' if pref.get('online_delivery')==1 else 'No' if pref.get('online_delivery')==0 else 'Any'}")
    print("="*50)
    
    if recommendations.empty:
        print("No recommendations found matching these criteria.")
        return
        
    print(f"Top {len(recommendations)} Recommended Restaurants:")
    for idx, row in recommendations.iterrows():
        print(f"\n{row['Restaurant Name']} ({row['Similarity Score']:.4f} match)")
        print(f"  Location:        {row['Locality']}, {row['City']}")
        print(f"  Cuisines:        {row['Cuisines']}")
        print(f"  Price Range:     {row['Price range']} | Rating: {row['Aggregate rating']} ({row['Votes']} votes)")
        print(f"  Table Booking:   {'Yes' if row['Has Table booking'] == 1 else 'No'}")
        print(f"  Online Delivery: {'Yes' if row['Has Online delivery'] == 1 else 'No'}")
    print("="*50)

if __name__ == "__main__":
    recommender = RestaurantRecommender("Dataset .csv")
    
    # Test Scenario 1: User wants Italian/Pizza in New Delhi, price range 3, with online delivery
    pref1 = {
        'city': 'New Delhi',
        'cuisines': ['Italian', 'Pizza'],
        'price_range': 3,
        'table_booking': None,
        'online_delivery': 1
    }
    recs1 = recommender.recommend(pref1, top_n=5)
    print_recommendations(pref1, recs1)
    
    # Test Scenario 2: User wants North Indian/Mughlai in Gurgaon, price range 2, no online delivery
    pref2 = {
        'city': 'Gurgaon',
        'cuisines': ['North Indian', 'Mughlai'],
        'price_range': 2,
        'table_booking': None,
        'online_delivery': 0
    }
    recs2 = recommender.recommend(pref2, top_n=5)
    print_recommendations(pref2, recs2)

    # Test Scenario 3: User wants Japanese/Sushi in New Delhi, price range 4, with table booking
    pref3 = {
        'city': 'New Delhi',
        'cuisines': ['Japanese', 'Sushi'],
        'price_range': 4,
        'table_booking': 1,
        'online_delivery': None
    }
    recs3 = recommender.recommend(pref3, top_n=5)
    print_recommendations(pref3, recs3)
