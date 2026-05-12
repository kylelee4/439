import os
import ast
import pandas as pd
import numpy as np

def count_amenities(x):
    if pd.isna(x):
        return 0

    try:
        amenities = ast.literal_eval(x)
        return len(amenities)
    except:
        return 0

def clean_airbnb_data(raw_path, cleaned_path):
    df = pd.read_csv(raw_path)
    print("Original Shape:", df.shape)

    #cleanprice
    df = df.dropna(subset=["price"])
    df["price"] = (df["price"].astype(str).str.replace("$", "", regex=False).str.replace(",", "", regex=False))
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df = df.dropna(subset=["price"])
    df = df[df["price"] > 0]
    print("Cleaned price:", df.shape)

    #cleanoutlier
    upper_limit = df["price"].quantile(0.99)
    df = df[df["price"] <= upper_limit]
    print("After removing price outliers:", df.shape)
    print("Max price after filtering:", df["price"].max())

    #logtransform
    df["log_price"] = np.log1p(df["price"])

    #cleanpercentage
    percentage_cols = ["host_response_rate", "host_acceptance_rate"]
    for col in percentage_cols:
        if col in df.columns:
            df[col] = (
                df[col]
                .astype(str)
                .str.replace("%", "", regex=False)
                .replace("nan", np.nan)
            )
            df[col] = pd.to_numeric(df[col], errors="coerce")
    
    #amenitycount
    if "amenities" in df.columns:
        df["amenity_count"] = df["amenities"].apply(count_amenities)

    #cleanboolean
    boolean_cols = ["host_is_superhost", "host_has_profile_pic", "host_identity_verified", "instant_bookable", "has_availability"]
    for col in boolean_cols:
        if col in df.columns:
            df[col] = df[col].map({"t": 1, "f": 0})

    #modelfeatures
    numeric_features = [
        "latitude",
        "longitude",
        "accommodates",
        "bathrooms",
        "bedrooms",
        "beds",
        "minimum_nights",
        "maximum_nights",
        "availability_30",
        "availability_60",
        "availability_90",
        "availability_365",
        "number_of_reviews",
        "number_of_reviews_ltm",
        "number_of_reviews_l30d",
        "review_scores_rating",
        "review_scores_accuracy",
        "review_scores_cleanliness",
        "review_scores_checkin",
        "review_scores_communication",
        "review_scores_location",
        "review_scores_value",
        "reviews_per_month",
        "host_response_rate",
        "host_acceptance_rate",
        "host_listings_count",
        "host_total_listings_count",
        "calculated_host_listings_count",
        "calculated_host_listings_count_entire_homes",
        "calculated_host_listings_count_private_rooms",
        "calculated_host_listings_count_shared_rooms",
        "host_age_days",
        "amenity_count",
        "host_is_superhost",
        "host_has_profile_pic",
        "host_identity_verified",
        "instant_bookable",
        "has_availability"
    ]
    categorical_features = [
        "neighbourhood_cleansed",
        "neighbourhood_group_cleansed",
        "property_type",
        "room_type",
        "host_response_time"
    ]

    numeric_features = [col for col in numeric_features if col in df.columns]
    categorical_features = [col for col in categorical_features if col in df.columns]
    selected_features = numeric_features + categorical_features
    cleaned_df = df[selected_features + ["price", "log_price"]].copy()

    #save
    os.makedirs(os.path.dirname(cleaned_path), exist_ok=True)
    cleaned_df.to_csv(cleaned_path, index=False)
    print("Cleaned dataset saved as:", cleaned_path)
    print("Cleaned dataset shape:", cleaned_df.shape)
    return cleaned_df