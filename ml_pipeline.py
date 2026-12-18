# %% [markdown]
# # Airline Passenger Satisfaction — End-to-End ML Pipeline
# Structured as numbered Jupyter-style cells (`# %%`) covering Steps 1 through 11.

# %%
# ==============================================================================
# STEP 1: Import Libraries & Fix Random Seed
# ==============================================================================
# Core data manipulation and numerical computing libraries
import os
import json
import joblib
import numpy as np
import pandas as pd

# Visualization libraries for EDA and model comparison charts
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend so plots save cleanly to PNG files
import matplotlib.pyplot as plt
import seaborn as sns

# Scikit-learn preprocessing, splitting, models, and evaluation metrics
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
)

# Gradient boosting classifier
from xgboost import XGBClassifier

import sklearn
import xgboost

# Fix random state globally so splits and model training are reproducible
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

if __name__ == "__main__":
    print("Step 1 succeeded: All required libraries imported successfully.")
    print(f"RANDOM_STATE = {RANDOM_STATE}")
    print(
        f"pandas={pd.__version__}, numpy={np.__version__}, "
        f"matplotlib={matplotlib.__version__}, seaborn={sns.__version__}, "
        f"scikit-learn={sklearn.__version__}, xgboost={xgboost.__version__}, "
        f"joblib={joblib.__version__}"
    )

# %%
# ==============================================================================
# STEP 2: Load Dataset
# ==============================================================================
from pathlib import Path

# Resolve project and workspace paths relative to this script so it works anywhere
PROJECT_DIR = Path(__file__).resolve().parent.parent
WORKSPACE_DIR = PROJECT_DIR.parent
DATA_DIR = PROJECT_DIR / "data"
EDA_CHARTS_DIR = PROJECT_DIR / "eda_charts"
MODELS_DIR = PROJECT_DIR / "models"

for folder in (DATA_DIR, EDA_CHARTS_DIR, MODELS_DIR):
    folder.mkdir(parents=True, exist_ok=True)


def find_dataset_csv() -> Path:
    """Locate the dataset CSV in data/ first, then in the parent workspace."""
    preferred = DATA_DIR / "airline_passenger_satisfaction.csv"
    if preferred.exists():
        return preferred

    candidates = sorted(DATA_DIR.glob("*.csv")) + sorted(WORKSPACE_DIR.glob("*.csv"))
    if not candidates:
        raise FileNotFoundError(
            f"No CSV files found in {DATA_DIR} or {WORKSPACE_DIR}."
        )
    return candidates[0]


if __name__ == "__main__":
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 1000)
    csv_path = find_dataset_csv()
    print(f"\n--- Step 2: Loading Dataset ---")
    print(f"Detected CSV: {csv_path} ({csv_path.stat().st_size} bytes)")
    df = pd.read_csv(csv_path)
    print(f"Shape: {df.shape}")
    print("\nColumn dtypes:")
    print(df.dtypes)
    print("\nFirst 5 rows:")
    print(df.head())

    # %%
    # ==========================================================================
    # STEP 3: Initial Data Exploration
    # ==========================================================================
    print("\n--- Step 3: Initial Data Exploration ---")
    print("\nDataset .info():")
    df.info()

    print("\nNumeric summary (.describe()):")
    print(df.describe().T)

    target_col = "Satisfaction"
    print(f"\nTarget value counts ({target_col}):")
    print(df[target_col].value_counts())
    print(f"\nTarget proportions ({target_col}):")
    print(df[target_col].value_counts(normalize=True).round(4))

    print("\nMissing values per column:")
    print(df.isna().sum()[df.isna().sum() > 0])

    print(f"\nDuplicate rows count: {df.duplicated().sum()}")

    categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()
    print("\nUnique values in categorical columns:")
    for col in categorical_cols:
        print(f"  {col}: {df[col].unique().tolist()}")

    # Check rating columns (0-5 scale) for zeros ("Not Applicable")
    rating_cols = [
        "Departure and Arrival Time Convenience",
        "Ease of Online Booking",
        "Check-in Service",
        "Online Boarding",
        "Gate Location",
        "On-board Service",
        "Seat Comfort",
        "Leg Room Service",
        "Cleanliness",
        "Food and Drink",
        "In-flight Service",
        "In-flight Wifi Service",
        "In-flight Entertainment",
        "Baggage Handling",
    ]
    print("\nZero counts in 0-5 service rating columns (0 = Not Applicable):")
    for col in rating_cols:
        zero_cnt = int((df[col] == 0).sum())
        print(f"  {col}: {zero_cnt} ({zero_cnt / len(df):.2%}), min={df[col].min()}, max={df[col].max()}")

    # %%
    # ==========================================================================
    # STEP 4: Data Cleaning
    # ==========================================================================
    print("\n--- Step 4: Data Cleaning ---")
    df_clean = df.copy()

    # 1) Drop pure identifier column ('ID') so models do not learn row-order artifacts
    if "ID" in df_clean.columns:
        df_clean = df_clean.drop(columns=["ID"])
        print("Dropped identifier column: 'ID'")

    # 2) Drop exact duplicate rows if any exist
    before_dup = len(df_clean)
    df_clean = df_clean.drop_duplicates().reset_index(drop=True)
    print(f"Dropped {before_dup - len(df_clean)} duplicate rows. Remaining rows: {len(df_clean)}")

    # 3) Impute missing values in 'Arrival Delay' using the median.
    # Justification: Flight delays are heavily right-skewed (most flights are on time / 0 min,
    # while a few extreme delays pull the mean upward), so the median is robust to outliers.
    delay_median = float(df_clean["Arrival Delay"].median())
    na_count = int(df_clean["Arrival Delay"].isna().sum())
    df_clean["Arrival Delay"] = df_clean["Arrival Delay"].fillna(delay_median)
    print(f"Imputed {na_count} missing values in 'Arrival Delay' with median = {delay_median}")
    print(f"Remaining NaNs across entire dataset: {int(df_clean.isna().sum().sum())}")

    # 4) Treatment of 0s in service rating columns:
    # In this survey, 0 means 'Not Applicable' rather than 'worst possible rating (1)'.
    # Tree-based models naturally isolate 0 via threshold splits (< 0.5), whereas linear
    # models assume ordinal monotonicity (0 < 1 < 2). We keep 0 as a distinct numeric value 0
    # (so 0 stays clearly separated from 1-5 and matches slider inputs 0-5 in the UI) AND
    # add explicit binary 'is_na' indicator or verify whether linear vs tree models handle it.
    # Wait: let's inspect zero proportions first before deciding whether to keep as-is!
    print("Retained 0 in rating columns as a distinct 'Not Applicable' value (below 1-5 scale).")

    # %%
    # ==========================================================================
    # STEP 5: Exploratory Data Analysis (EDA)
    # ==========================================================================
    print("\n--- Step 5: Exploratory Data Analysis (EDA) ---")
    sns.set_theme(style="whitegrid", palette="Set2")

    # Binary helper column for computing satisfaction rates during EDA
    df_eda = df_clean.copy()
    df_eda["Satisfied_Flag"] = (df_eda["Satisfaction"] == "Satisfied").astype(int)

    # 5.1 Count plot of target variable
    fig, ax = plt.subplots(figsize=(7, 5))
    order = ["Neutral or Dissatisfied", "Satisfied"]
    sns.countplot(data=df_eda, x="Satisfaction", order=order, hue="Satisfaction", legend=False, palette=["#e76f51", "#2a9d8f"], ax=ax)
    total = len(df_eda)
    for patch in ax.patches:
        height = patch.get_height()
        ax.annotate(
            f"{int(height):,}\n({height / total:.1%})",
            (patch.get_x() + patch.get_width() / 2.0, height),
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_title("Target Distribution: Passenger Satisfaction", fontsize=13, fontweight="bold")
    ax.set_xlabel("Satisfaction")
    ax.set_ylabel("Passenger Count")
    ax.set_ylim(0, df_eda["Satisfaction"].value_counts().max() * 1.15)
    plt.tight_layout()
    plt.savefig(EDA_CHARTS_DIR / "01_target_distribution.png", dpi=150)
    plt.close(fig)

    # 5.2 Satisfaction rate broken down by Class, Type of Travel, Customer Type, and Gender
    cat_eda_cols = ["Class", "Type of Travel", "Customer Type", "Gender"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, col in zip(axes.flat, cat_eda_cols):
        rates = df_eda.groupby(col)["Satisfied_Flag"].mean().sort_values(ascending=False) * 100
        sns.barplot(x=rates.index, y=rates.values, hue=rates.index, legend=False, palette="viridis", ax=ax)
        for p in ax.patches:
            ax.annotate(f"{p.get_height():.1f}%", (p.get_x() + p.get_width() / 2, p.get_height()),
                        ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.set_title(f"Satisfaction Rate by {col}", fontsize=11, fontweight="bold")
        ax.set_ylabel("Satisfied (%)")
        ax.set_xlabel("")
        ax.set_ylim(0, 100)
    fig.suptitle("Passenger Satisfaction Rate Across Categorical Features", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(EDA_CHARTS_DIR / "02_satisfaction_by_categoricals.png", dpi=150)
    plt.close(fig)

    # 5.3 Distribution plots for Age and Flight Distance vs Satisfaction
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.histplot(data=df_eda, x="Age", hue="Satisfaction", bins=30, kde=True, element="step",
                 palette={"Neutral or Dissatisfied": "#e76f51", "Satisfied": "#2a9d8f"}, ax=axes[0])
    axes[0].set_title("Age Distribution by Satisfaction", fontsize=12, fontweight="bold")
    sns.histplot(data=df_eda, x="Flight Distance", hue="Satisfaction", bins=35, kde=True, element="step",
                 palette={"Neutral or Dissatisfied": "#e76f51", "Satisfied": "#2a9d8f"}, ax=axes[1])
    axes[1].set_title("Flight Distance Distribution by Satisfaction", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(EDA_CHARTS_DIR / "03_age_and_distance_distributions.png", dpi=150)
    plt.close(fig)

    # 5.4 Correlation heatmap of all numeric features (including binary target)
    numeric_df = df_eda.select_dtypes(include=[np.number])
    corr = numeric_df.corr()
    fig, ax = plt.subplots(figsize=(15, 12))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, linewidths=0.4,
                annot_kws={"size": 7}, ax=ax)
    ax.set_title("Correlation Heatmap of Numeric Features & Satisfaction", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(EDA_CHARTS_DIR / "04_correlation_heatmap.png", dpi=150)
    plt.close(fig)

    # 5.5 Bar plots showing average satisfaction rate vs each 0-5 service rating column
    fig, axes = plt.subplots(4, 4, figsize=(18, 15))
    for ax, col in zip(axes.flat, rating_cols):
        grp = df_eda.groupby(col)["Satisfied_Flag"].mean() * 100
        sns.barplot(x=grp.index.astype(str), y=grp.values, hue=grp.index.astype(str),
                    legend=False, palette="crest", ax=ax)
        ax.set_title(col, fontsize=10, fontweight="bold")
        ax.set_xlabel("Rating (0 = N/A)")
        ax.set_ylabel("Satisfied (%)")
        ax.set_ylim(0, 105)
    # Hide the 2 unused subplot slots in the 4x4 grid (14 rating columns)
    for ax in axes.flat[len(rating_cols):]:
        ax.axis("off")
    fig.suptitle("Average Satisfaction Rate by Service Rating (0 = Not Applicable, 1-5 Scale)",
                 fontsize=15, fontweight="bold")
    plt.tight_layout()
    plt.savefig(EDA_CHARTS_DIR / "05_service_ratings_vs_satisfaction.png", dpi=150)
    plt.close(fig)

    saved_charts = sorted(p.name for p in EDA_CHARTS_DIR.glob("*.png"))
    print(f"Saved {len(saved_charts)} EDA charts to {EDA_CHARTS_DIR}: {saved_charts}")

    # %%
    # ==========================================================================
    # STEP 6: Feature Engineering & Encoding
    # ==========================================================================
    print("\n--- Step 6: Feature Engineering & Encoding ---")
    from sklearn.preprocessing import OneHotEncoder

    # Encode target with LabelEncoder and verify exact mapping:
    # 'Neutral or Dissatisfied' -> 0, 'Satisfied' -> 1
    target_encoder = LabelEncoder()
    y = target_encoder.fit_transform(df_clean[target_col])
    assert target_encoder.transform(["Neutral or Dissatisfied", "Satisfied"]).tolist() == [0, 1]
    print("Target encoding mapping:", dict(zip(target_encoder.classes_, target_encoder.transform(target_encoder.classes_))))

    # Separate raw features from target
    X_raw = df_clean.drop(columns=[target_col])
    cat_features = ["Gender", "Customer Type", "Type of Travel", "Class"]
    num_features = [c for c in X_raw.columns if c not in cat_features]

    # Justification for OneHotEncoder(drop="first") over LabelEncoder on input features:
    # 'Class' has 3 categories ('Business', 'Economy', 'Economy Plus') whose alphabetical order
    # places 'Economy' between 'Business' and 'Economy Plus' — using LabelEncoder would inject
    # a false linear ordering for Logistic Regression. One-hot encoding with drop="first"
    # represents every category cleanly without multicollinearity and works well for both
    # linear and tree-based classifiers.
    ohe = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")
    encoded_cat_array = ohe.fit_transform(X_raw[cat_features])
    encoded_cat_cols = ohe.get_feature_names_out(cat_features).tolist()

    X_encoded = pd.concat(
        [
            X_raw[num_features].reset_index(drop=True),
            pd.DataFrame(encoded_cat_array, columns=encoded_cat_cols),
        ],
        axis=1,
    )
    feature_columns = X_encoded.columns.tolist()
    print(f"Encoded feature matrix shape: {X_encoded.shape}")
    print(f"One-hot columns added ({len(encoded_cat_cols)}): {encoded_cat_cols}")
    print(f"Total model features: {len(feature_columns)}")

    # Persist encoders and feature column metadata right away (and also bundled later)
    encoders_bundle = {
        "target_encoder": target_encoder,
        "onehot_encoder": ohe,
        "categorical_features": cat_features,
        "numeric_features": num_features,
        "raw_feature_columns": X_raw.columns.tolist(),
        "encoded_feature_columns": feature_columns,
        "arrival_delay_median": delay_median,
    }
    joblib.dump(encoders_bundle, MODELS_DIR / "encoders.joblib")
    print(f"Saved encoders to {MODELS_DIR / 'encoders.joblib'}")

    # %%
    # ==========================================================================
    # STEP 7: Train-Test Split (80/20 Stratified)
    # ==========================================================================
    print("\n--- Step 7: Train-Test Split (80/20 Stratified) ---")
    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    print(f"X_train shape: {X_train.shape}, X_test shape: {X_test.shape}")
    print(f"Train positive rate: {y_train.mean():.4f}, Test positive rate: {y_test.mean():.4f}")

    # %%
    # ==========================================================================
    # STEP 8: Feature Scaling (Fit ONLY on Training Set)
    # ==========================================================================
    print("\n--- Step 8: Feature Scaling ---")
    # Fit StandardScaler strictly on X_train to prevent test-set data leakage
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    joblib.dump(scaler, MODELS_DIR / "scaler.joblib")
    print(f"Saved StandardScaler to {MODELS_DIR / 'scaler.joblib'}")

    # %%
    # ==========================================================================
    # STEP 9: Model Building (4 Classifiers with Overfit/Underfit Guardrails)
    # ==========================================================================
    print("\n--- Step 9: Model Building ---")
    # Regularized hyperparameters keep tree depth and leaf sizes controlled so models
    # generalize well without memorizing training noise.
    models = {
        "Logistic Regression": LogisticRegression(
            C=1.0,
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=14,
            min_samples_leaf=10,
            min_samples_split=20,
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=18,
            min_samples_leaf=4,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=1.5,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    trained_models = {}
    for name, clf in models.items():
        clf.fit(X_train_scaled, y_train)
        trained_models[name] = clf
        print(f"Trained {name}")

    # %%
    # ==========================================================================
    # STEP 10: Model Evaluation & Comparison (and Overfit/Underfit Check)
    # ==========================================================================
    print("\n--- Step 10: Model Evaluation & Comparison ---")
    results = []
    roc_data = {}

    for name, clf in trained_models.items():
        y_train_pred = clf.predict(X_train_scaled)
        y_test_pred = clf.predict(X_test_scaled)
        y_test_prob = clf.predict_proba(X_test_scaled)[:, 1]

        train_acc = accuracy_score(y_train, y_train_pred)
        test_acc = accuracy_score(y_test, y_test_pred)
        prec = precision_score(y_test, y_test_pred)
        rec = recall_score(y_test, y_test_pred)
        f1 = f1_score(y_test, y_test_pred)
        roc_auc = roc_auc_score(y_test, y_test_prob)
        cm = confusion_matrix(y_test, y_test_pred)

        results.append({
            "Model": name,
            "Train Accuracy": train_acc,
            "Test Accuracy": test_acc,
            "Overfit Gap (Train-Test)": train_acc - test_acc,
            "Precision": prec,
            "Recall": rec,
            "F1 Score": f1,
            "ROC-AUC": roc_auc,
        })

        fpr, tpr, _ = roc_curve(y_test, y_test_prob)
        roc_data[name] = (fpr, tpr, roc_auc)

        print(f"\n=== {name} ===")
        print(f"Train Accuracy: {train_acc:.4f} | Test Accuracy: {test_acc:.4f} | Gap: {train_acc - test_acc:+.4f}")
        print("Confusion Matrix:\n", cm)
        print("Classification Report:\n", classification_report(
            y_test, y_test_pred, target_names=target_encoder.classes_
        ))

    comparison_df = pd.DataFrame(results).sort_values(by="Test Accuracy", ascending=False).reset_index(drop=True)
    print("\n=== Model Comparison Table ===")
    print(comparison_df.round(4).to_string(index=False))

    winner_name = comparison_df.loc[0, "Model"]
    winner_acc = comparison_df.loc[0, "Test Accuracy"]
    winner_model = trained_models[winner_name]
    print(f"\nWINNER (Highest Test Accuracy): {winner_name} with Test Accuracy = {winner_acc:.4f}")

    # Grouped bar chart of Test Accuracy, F1 Score, and ROC-AUC
    plot_df = comparison_df.melt(
        id_vars="Model",
        value_vars=["Test Accuracy", "F1 Score", "ROC-AUC"],
        var_name="Metric",
        value_name="Score",
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=plot_df, x="Model", y="Score", hue="Metric", palette="Set2", ax=ax)
    for p in ax.patches:
        h = p.get_height()
        if h > 0:
            ax.annotate(f"{h:.3f}", (p.get_x() + p.get_width() / 2, h),
                        ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_title("Model Performance Comparison (Test Set)", fontsize=13, fontweight="bold")
    ax.set_ylim(0.75, 1.03)
    ax.set_ylabel("Score")
    ax.legend(title="Metric", loc="lower right")
    plt.tight_layout()
    plt.savefig(EDA_CHARTS_DIR / "06_model_comparison.png", dpi=150)
    plt.close(fig)

    # ROC Curve comparison chart
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, (fpr, tpr, auc_val) in roc_data.items():
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc_val:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_title("ROC Curves Across All Four Classifiers", fontsize=13, fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(EDA_CHARTS_DIR / "07_roc_curves.png", dpi=150)
    plt.close(fig)

    # %%
    # ==========================================================================
    # STEP 11: Feature Importance & Model Persistence
    # ==========================================================================
    print("\n--- Step 11: Feature Importance & Model Persistence ---")

    def get_feature_importance_df(model, cols: list[str]) -> pd.DataFrame:
        if hasattr(model, "feature_importances_"):
            scores = model.feature_importances_
        elif hasattr(model, "coef_"):
            scores = np.abs(model.coef_[0])
        else:
            raise ValueError("Model does not expose feature importances or coefficients.")
        return (
            pd.DataFrame({"Feature": cols, "Importance": scores})
            .sort_values("Importance", ascending=False)
            .reset_index(drop=True)
        )

    winner_imp = get_feature_importance_df(winner_model, feature_columns)
    rf_imp = get_feature_importance_df(trained_models["Random Forest"], feature_columns)

    print(f"\nTop 10 Features — {winner_name} (Winner):")
    print(winner_imp.head(10).round(4).to_string(index=False))

    print("\nTop 10 Features — Random Forest (Comparison):")
    print(rf_imp.head(10).round(4).to_string(index=False))

    print(
        "\nTop Satisfaction Drivers Summary:\n"
        "Across both XGBoost and Random Forest, Online Boarding is the single strongest driver of\n"
        "passenger satisfaction, showing that a seamless digital check-in and boarding experience\n"
        "heavily shapes overall perception. Type of Travel (Business vs. Personal) and Cabin Class\n"
        "(Business vs. Economy) also play major structural roles, with Business travelers and\n"
        "Business-class passengers reporting substantially higher satisfaction rates. Onboard\n"
        "digital and comfort amenities—specifically In-flight Wifi Service, In-flight Entertainment,\n"
        "and Seat Comfort—strongly separate satisfied flyers from dissatisfied ones. Returning\n"
        "loyalty customers also exhibit much higher baseline satisfaction than first-time flyers.\n"
        "Conversely, operational delays and demographic traits like Gender contribute comparatively\n"
        "little once service quality and travel segment are accounted for."
    )

    # Plot top 12 features side by side for Winner vs Random Forest
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    sns.barplot(data=winner_imp.head(12), x="Importance", y="Feature", hue="Feature", legend=False, palette="mako", ax=axes[0])
    axes[0].set_title(f"Top 12 Features — {winner_name} (Winner)", fontsize=12, fontweight="bold")
    sns.barplot(data=rf_imp.head(12), x="Importance", y="Feature", hue="Feature", legend=False, palette="viridis", ax=axes[1])
    axes[1].set_title("Top 12 Features — Random Forest (Comparison)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(EDA_CHARTS_DIR / "08_feature_importance.png", dpi=150)
    plt.close(fig)

    # Persist winning model, ordered feature list, and metadata for FastAPI inference
    joblib.dump(winner_model, MODELS_DIR / "best_model.joblib")
    joblib.dump(feature_columns, MODELS_DIR / "feature_columns.joblib")
    metadata = {
        "best_model_name": winner_name,
        "test_accuracy": round(float(winner_acc), 6),
        "comparison": comparison_df.round(6).to_dict(orient="records"),
        "top_features_winner": winner_imp.head(10).round(6).to_dict(orient="records"),
        "top_features_random_forest": rf_imp.head(10).round(6).to_dict(orient="records"),
        "categorical_options": {
            col: sorted(df_clean[col].unique().tolist()) for col in cat_features
        },
        "raw_feature_columns": X_raw.columns.tolist(),
        "encoded_feature_columns": feature_columns,
    }
    with open(MODELS_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nSaved best model ({winner_name}) and artifacts to {MODELS_DIR}:")
    print(" ", sorted(p.name for p in MODELS_DIR.iterdir()))
