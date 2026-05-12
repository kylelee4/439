import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

def evaluate_model(model_name, y_test_log, y_pred_log):
    y_test_price = np.expm1(y_test_log)
    y_pred_price = np.expm1(y_pred_log)

    mae = mean_absolute_error(y_test_price, y_pred_price)
    mse = mean_squared_error(y_test_price, y_pred_price)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test_price, y_pred_price)

    return {
        "Model": model_name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2,
    }

def plot_predicted_vs_actual(y_test_log, y_pred_log, model_name, figures_dir): #prediction vs actual
    os.makedirs(figures_dir, exist_ok=True)
    y_test_price = np.expm1(y_test_log)
    y_pred_price = np.expm1(y_pred_log)

    plt.figure(figsize=(7, 6))
    plt.scatter(y_test_price, y_pred_price, alpha=0.3, s=10)
    plt.xlabel("Actual Price")
    plt.ylabel("Predicted Price")
    plt.title(f"Predicted vs. Actual Prices: {model_name}")
    plt.tight_layout()

    filename = model_name.lower().replace(" ", "_") + "_predicted_vs_actual.png"
    path = os.path.join(figures_dir, filename)

    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved figure:", path)

def plot_residuals(y_test_log, y_pred_log, model_name, figures_dir): #residual plot
    os.makedirs(figures_dir, exist_ok=True)
    y_test_price = np.expm1(y_test_log)
    y_pred_price = np.expm1(y_pred_log)
    residuals = y_test_price - y_pred_price

    plt.figure(figsize=(7, 5))
    plt.scatter(y_pred_price, residuals, alpha=0.3, s=10)
    plt.axhline(y=0, linestyle="--")
    plt.xlabel("Predicted Price")
    plt.ylabel("Residuals")
    plt.title(f"Residual Plot: {model_name}")
    plt.tight_layout()

    filename = model_name.lower().replace(" ", "_") + "_residuals.png"
    path = os.path.join(figures_dir, filename)

    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved figure:", path)

def plot_model_metric_comparison(results_df, figures_dir):
    """
    Creates bar charts comparing MAE, RMSE, and R2 across models.
    """

    os.makedirs(figures_dir, exist_ok=True)

    metrics = ["MAE", "RMSE", "R2"]

    for metric in metrics:
        plt.figure(figsize=(8, 5))
        plt.bar(results_df["Model"], results_df[metric])
        plt.xlabel("Model")
        plt.ylabel(metric)
        plt.title(f"Model Comparison by {metric}")
        plt.xticks(rotation=30)
        plt.tight_layout()

        filename = f"model_comparison_{metric.lower()}.png"
        path = os.path.join(figures_dir, filename)

        plt.savefig(path, dpi=300, bbox_inches="tight")
        plt.close()

        print("Saved figure:", path)


def plot_absolute_error_distribution(predictions_df, figures_dir):
    """
    Compares the distribution of absolute errors across models.
    Lower and more left-shifted distributions are better.
    """

    os.makedirs(figures_dir, exist_ok=True)

    plt.figure(figsize=(9, 6))

    for model_name in predictions_df["Model"].unique():
        model_data = predictions_df[predictions_df["Model"] == model_name]
        abs_errors = np.abs(model_data["Actual Price"] - model_data["Predicted Price"])

        plt.hist(abs_errors, bins=50, alpha=0.4, label=model_name)

    plt.xlabel("Absolute Error")
    plt.ylabel("Number of Listings")
    plt.title("Distribution of Absolute Prediction Errors")
    plt.legend()
    plt.tight_layout()

    path = os.path.join(figures_dir, "absolute_error_distribution.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()

    print("Saved figure:", path)


def plot_mean_absolute_error_by_price_bin(predictions_df, figures_dir):
    """
    Groups listings by actual price range and compares mean absolute error
    for each model within each price bin.
    """

    os.makedirs(figures_dir, exist_ok=True)

    # Create price bins based on actual price
    bins = [0, 100, 200, 300, 500, 800, 1300]
    labels = ["$0-100", "$100-200", "$200-300", "$300-500", "$500-800", "$800+"]

    predictions_df = predictions_df.copy()
    predictions_df["Price Bin"] = pd.cut(
        predictions_df["Actual Price"],
        bins=bins,
        labels=labels,
        include_lowest=True
    )

    predictions_df["Absolute Error"] = np.abs(
        predictions_df["Actual Price"] - predictions_df["Predicted Price"]
    )

    error_by_bin = (
        predictions_df
        .groupby(["Price Bin", "Model"], observed=False)["Absolute Error"]
        .mean()
        .reset_index()
    )

    pivot_df = error_by_bin.pivot(
        index="Price Bin",
        columns="Model",
        values="Absolute Error"
    )

    print("\nMean absolute error by price bin:")
    print(pivot_df)

    pivot_df.plot(kind="bar", figsize=(10, 6))
    plt.xlabel("Actual Price Range")
    plt.ylabel("Mean Absolute Error")
    plt.title("Mean Absolute Error by Actual Price Range")
    plt.xticks(rotation=30)
    plt.tight_layout()

    path = os.path.join(figures_dir, "mae_by_price_bin.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()

    print("Saved figure:", path)


def plot_combined_predicted_vs_actual(predictions_df, figures_dir):
    """
    Creates one predicted vs actual plot comparing all models.
    This includes a diagonal ideal prediction line.
    """

    os.makedirs(figures_dir, exist_ok=True)

    plt.figure(figsize=(8, 7))

    for model_name in predictions_df["Model"].unique():
        model_data = predictions_df[predictions_df["Model"] == model_name]

        plt.scatter(
            model_data["Actual Price"],
            model_data["Predicted Price"],
            alpha=0.25,
            s=8,
            label=model_name
        )

    max_price = max(
        predictions_df["Actual Price"].max(),
        predictions_df["Predicted Price"].max()
    )

    plt.plot([0, max_price], [0, max_price], linestyle="--", label="Perfect Prediction")

    plt.xlabel("Actual Price")
    plt.ylabel("Predicted Price")
    plt.title("Predicted vs. Actual Prices Across Models")
    plt.legend()
    plt.tight_layout()

    path = os.path.join(figures_dir, "combined_predicted_vs_actual.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()

    print("Saved figure:", path)


def plot_error_boxplot_by_model(predictions_df, figures_dir):
    """
    Creates a boxplot of absolute errors for each model.
    This is useful because scatterplots can look similar even when errors differ.
    """

    os.makedirs(figures_dir, exist_ok=True)

    model_names = predictions_df["Model"].unique()

    error_data = []

    for model_name in model_names:
        model_data = predictions_df[predictions_df["Model"] == model_name]
        abs_errors = np.abs(model_data["Actual Price"] - model_data["Predicted Price"])
        error_data.append(abs_errors)

    plt.figure(figsize=(9, 6))
    plt.boxplot(error_data, labels=model_names, showfliers=False)
    plt.xlabel("Model")
    plt.ylabel("Absolute Error")
    plt.title("Absolute Error Distribution by Model")
    plt.xticks(rotation=30)
    plt.tight_layout()

    path = os.path.join(figures_dir, "absolute_error_boxplot_by_model.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()

    print("Saved figure:", path)

def get_feature_names(preprocessor, numeric_features, categorical_features): #feature names after preprocessing
    feature_names = []
    feature_names.extend(numeric_features)
    onehot = preprocessor.named_transformers_["cat"].named_steps["onehot"]

    encoded_cat_features = onehot.get_feature_names_out(categorical_features)
    feature_names.extend(encoded_cat_features)
    return np.array(feature_names)

def train_and_evaluate_models(cleaned_path, figures_dir="outputs/figures"): #main
    df = pd.read_csv(cleaned_path)

    print("\nDataset shape:", df.shape)
    y = df["log_price"]
    X = df.drop(columns=["price", "log_price"])

    numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object"]).columns.tolist()
    print("Number of numerical features:", len(numeric_features))
    print("Number of categorical features:", len(categorical_features))

    #train-test split with 80/20
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
    )
    print("X_train shape:", X_train.shape)
    print("X_test shape:", X_test.shape)

    #preprocess
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            n_jobs=-1,
            max_depth=20,
        ),
    }

    if XGBOOST_AVAILABLE:
        models["XGBoost"] = XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            objective="reg:squarederror",
            n_jobs=-1,
        )
    else:
        print("No XGBoost")

    #train and evaluate
    results = []
    all_predictions = []

    for model_name, model in models.items():
        print(f"\nTraining {model_name}...")
        pipeline = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ])
        pipeline.fit(X_train, y_train)
        y_pred_log = pipeline.predict(X_test)
        y_test_price = np.expm1(y_test)
        y_pred_price = np.expm1(y_pred_log)

        model_predictions = pd.DataFrame({
            "Model": model_name,
            "Actual Price": y_test_price,
            "Predicted Price": y_pred_price,
        })
        all_predictions.append(model_predictions)

        metrics = evaluate_model(model_name, y_test, y_pred_log)
        results.append(metrics)
        print(metrics)
        plot_predicted_vs_actual(
            y_test_log=y_test,
            y_pred_log=y_pred_log,
            model_name=model_name,
            figures_dir=figures_dir,
        )
        plot_residuals(
            y_test_log=y_test,
            y_pred_log=y_pred_log,
            model_name=model_name,
            figures_dir=figures_dir
        )
    
    #save
    results_df = pd.DataFrame(results)
    os.makedirs("outputs", exist_ok=True)
    results_path = "outputs/model_results.csv"
    results_df.to_csv(results_path, index=False)

    print("\nModel results:")
    print(results_df)
    print("Saved model results to:", results_path)

    predictions_df = pd.concat(all_predictions, ignore_index=True)
    predictions_path = "outputs/all_model_predictions.csv"
    predictions_df.to_csv(predictions_path, index=False)
    plot_model_metric_comparison(results_df, figures_dir)
    plot_absolute_error_distribution(predictions_df, figures_dir)
    plot_mean_absolute_error_by_price_bin(predictions_df, figures_dir)
    plot_combined_predicted_vs_actual(predictions_df, figures_dir)
    plot_error_boxplot_by_model(predictions_df, figures_dir)
    
    return results_df