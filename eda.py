import os
import pandas as pd
import matplotlib.pyplot as plt

def save_plot(filename, figures_dir): #saves plot
    os.makedirs(figures_dir, exist_ok=True)
    path = os.path.join(figures_dir, filename)
    plt.savefig(path, dpi=300, bbox_inches="tight")
    print("Saved figure:", path)

def run_eda(cleaned_path, figures_dir="outputs/figures"):
    df = pd.read_csv(cleaned_path)
    print("\n--- Exploratory Data Analysis ---")
    print("Dataset shape:", df.shape)
    print("\nFirst five rows:")
    print(df.head())
    print("\nSummary statistics:")
    print(df.describe())
    print("\nMissing values:")
    print(df.isna().sum().sort_values(ascending=False).head(20))
    print("\nPrice summary:")
    print(df["price"].describe())

    #(1) price dist
    plt.figure(figsize=(8, 5))
    plt.hist(df["price"], bins=50)
    plt.xlabel("Price")
    plt.ylabel("Number of Listings")
    plt.title("Distribution of Airbnb Listing Prices")
    plt.tight_layout()
    save_plot("price_distribution.png", figures_dir)
    plt.close()

    #(2) logprice dist
    plt.figure(figsize=(8, 5))
    plt.hist(df["log_price"], bins=50)
    plt.xlabel("Log Price")
    plt.ylabel("Number of Listings")
    plt.title("Distribution of Log-Transformed Airbnb Prices")
    plt.tight_layout()
    save_plot("log_price_distribution.png", figures_dir)
    plt.close()

    #(3) avgprice by neighborhood
    if "neighbourhood_group_cleansed" in df.columns:
        neighborhood_group_price = (
            df.groupby("neighbourhood_group_cleansed")["price"]
            .mean()
            .sort_values(ascending=False)
        )
        print("\nAverage price by neighborhood group:")
        print(neighborhood_group_price)

        plt.figure(figsize=(8, 5))
        neighborhood_group_price.plot(kind="bar")
        plt.xlabel("Neighborhood Group")
        plt.ylabel("Average Price")
        plt.title("Average Airbnb Price by Neighborhood Group")
        plt.xticks(rotation=45)
        plt.tight_layout()
        save_plot("average_price_by_neighborhood_group.png", figures_dir)
        plt.close()

    #(4) top 15 neighborhoods by avgprice
    if "neighbourhood_cleansed" in df.columns:
        top_neighborhoods = (
            df.groupby("neighbourhood_cleansed")["price"]
            .agg(["mean", "count"])
            .sort_values("mean", ascending=False)
        )
        top_neighborhoods = top_neighborhoods[top_neighborhoods["count"] >= 50]
        print("\nTop 15 neighborhoods by average price:")
        print(top_neighborhoods.head(15))

        plt.figure(figsize=(10, 6))
        top_neighborhoods["mean"].head(15).sort_values().plot(kind="barh")
        plt.xlabel("Average Price")
        plt.ylabel("Neighborhood")
        plt.title("Top 15 Neighborhoods by Average Airbnb Price")
        plt.tight_layout()
        save_plot("top_neighborhoods_by_price.png", figures_dir)
        plt.close()
    
    #(5) avgprice by accommodates
    if "accommodates" in df.columns:
        accommodates_price = df.groupby("accommodates")["price"].mean()

        plt.figure(figsize=(8, 5))
        plt.plot(accommodates_price.index, accommodates_price.values, marker="o")
        plt.xlabel("Accommodates")
        plt.ylabel("Average Price")
        plt.title("Average Price by Guest Capacity")
        plt.tight_layout()
        save_plot("average_price_by_accommodates.png", figures_dir)
        plt.close()

    #(6) avgprice by room type
    if "room_type" in df.columns:
        room_price = df.groupby("room_type")["price"].mean().sort_values(ascending=False)
        print("\nAverage price by room type:")
        print(room_price)

        plt.figure(figsize=(8, 5))
        room_price.plot(kind="bar")
        plt.xlabel("Room Type")
        plt.ylabel("Average Price")
        plt.title("Average Airbnb Price by Room Type")
        plt.xticks(rotation=45)
        plt.tight_layout()
        save_plot("average_price_by_room_type.png", figures_dir)
        plt.close()

    #(7) price vs reviews
    if "review_scores_rating" in df.columns:
        plt.figure(figsize=(8, 5))
        plt.scatter(df["review_scores_rating"], df["price"], alpha=0.3, s=10)
        plt.xlabel("Review Score Rating")
        plt.ylabel("Price")
        plt.title("Price vs. Review Score Rating")
        plt.tight_layout()
        save_plot("price_vs_review_score_rating.png", figures_dir)
        plt.close()
    
    #(8) price vs availability
    if "availability_365" in df.columns:
        plt.figure(figsize=(8, 5))
        plt.scatter(df["availability_365"], df["price"], alpha=0.3, s=10)
        plt.xlabel("Availability 365")
        plt.ylabel("Price")
        plt.title("Price vs. Availability Throughout the Year")
        plt.tight_layout()
        save_plot("price_vs_availability_365.png", figures_dir)
        plt.close()

    #(9) geography by price
    if "latitude" in df.columns and "longitude" in df.columns:
        plt.figure(figsize=(8, 6))
        scatter = plt.scatter(
            df["longitude"],
            df["latitude"],
            c=df["price"],
            alpha=0.5,
            s=5
        )
        plt.colorbar(scatter, label="Price")
        plt.xlabel("Longitude")
        plt.ylabel("Latitude")
        plt.title("Airbnb Listing Prices by Geographic Location")
        plt.tight_layout()
        save_plot("geographic_price_distribution.png", figures_dir)
        plt.close()

    #(10) correlation matrix
    numeric_df = df.select_dtypes(include=["int64", "float64"])
    corr = numeric_df.corr()

    if "price" in corr.columns:
        price_corr = corr["price"].sort_values(ascending=False)
        print("\nCorrelation with price:")
        print(price_corr)

        plt.figure(figsize=(12, 10))
        plt.imshow(corr, aspect="auto")
        plt.colorbar()
        plt.xticks(range(len(corr.columns)), corr.columns, rotation=90)
        plt.yticks(range(len(corr.columns)), corr.columns)
        plt.title("Correlation Heatmap of Numerical Features")
        plt.tight_layout()
        save_plot("correlation_heatmap.png", figures_dir)
        plt.close()
    
    #summary
    if "price" in corr.columns:
        top_corr = (
            price_corr
            .drop("price")
            .abs()
            .sort_values(ascending=False)
            .head(15)
        )

        print("\nTop 15 numerical features correlated with price:")
        print(top_corr)

        plt.figure(figsize=(9, 6))
        top_corr.sort_values().plot(kind="barh")
        plt.xlabel("Absolute Correlation with Price")
        plt.ylabel("Feature")
        plt.title("Top Numerical Features Correlated with Airbnb Price")
        plt.tight_layout()
        save_plot("top_price_correlations.png", figures_dir)
        plt.close()

    print("\nEDA complete.")