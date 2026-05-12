from clean_data import clean_airbnb_data
from eda import run_eda
from train_models import train_and_evaluate_models

def main():
    raw_path = "listings.csv"
    cleaned_path = "outputs/cleaned_airbnb_listings.csv"
    figures_dir = "outputs/figures"

    clean_airbnb_data(raw_path, cleaned_path)
    run_eda(cleaned_path, figures_dir)
    train_and_evaluate_models(cleaned_path, figures_dir)

if __name__ == "__main__":
    main()