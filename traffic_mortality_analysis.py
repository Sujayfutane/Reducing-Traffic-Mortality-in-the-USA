# ================================================================
# PROJECT TITLE:
# REDUCING TRAFFIC MORTALITY IN THE USA
#
# COMPLETE DATA ANALYTICS AND MACHINE LEARNING PROJECT
#
# MODULES:
# 1. Data Collection
# 2. Data Cleaning and Preprocessing
# 3. Dataset Information
# 4. Exploratory Data Analysis
# 5. Geographical Analysis
# 6. Time Series Analysis
# 7. Statistical Analysis
# 8. Correlation Analysis
# 9. Machine Learning
# 10. Model Evaluation
# 11. Feature Importance
# 12. Interactive Dashboard
# ================================================================


# ================================================================
# 1. IMPORT LIBRARIES
# ================================================================

import os
import warnings
import logging
import webbrowser

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio

from scipy import stats

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.ensemble import (
    RandomForestRegressor,
    RandomForestClassifier,
    GradientBoostingRegressor
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    classification_report,
    confusion_matrix
)


warnings.filterwarnings("ignore")


# ================================================================
# 2. PROJECT CONFIGURATION
# ================================================================

BASE_DIR = r"G:\new Practice project\Reducing Traffic Mortality in the USA"

DATA_DIR = os.path.join(BASE_DIR, "data")

RAW_DIR = os.path.join(DATA_DIR, "raw")

PROCESSED_DIR = os.path.join(DATA_DIR, "processed")

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

GRAPH_DIR = os.path.join(OUTPUT_DIR, "graphs")

REPORT_DIR = os.path.join(OUTPUT_DIR, "reports")

DASHBOARD_DIR = os.path.join(OUTPUT_DIR, "dashboard")

LOG_DIR = os.path.join(BASE_DIR, "logs")


for directory in [
    RAW_DIR,
    PROCESSED_DIR,
    GRAPH_DIR,
    REPORT_DIR,
    DASHBOARD_DIR,
    LOG_DIR
]:

    os.makedirs(directory, exist_ok=True)


# ================================================================
# 3. LOGGING CONFIGURATION
# ================================================================

logging.basicConfig(
    filename=os.path.join(LOG_DIR, "project.log"),
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

sns.set_theme(style="whitegrid")

pio.templates.default = "plotly_white"


# ================================================================
# 4. DATA COLLECTION
# ================================================================

def load_dataset():

    print("\n[1/10] DATA COLLECTION")

    print("-" * 70)

    csv_files = [
        file for file in os.listdir(RAW_DIR)
        if file.lower().endswith(".csv")
    ]

    if not csv_files:

        raise FileNotFoundError(
            "No CSV dataset found.\n"
            f"Please place your dataset inside:\n{RAW_DIR}"
        )

    # Prefer the largest CSV file if multiple files exist.

    file_paths = [
        os.path.join(RAW_DIR, file)
        for file in csv_files
    ]

    file_path = max(
        file_paths,
        key=os.path.getsize
    )

    print("Dataset:", file_path)

    df = pd.read_csv(file_path)

    if df.empty:

        raise ValueError(
            "The selected dataset is empty."
        )

    print("\nDataset successfully loaded.")

    print("Total Records:", len(df))

    print("Total Columns:", len(df.columns))

    print("\nAvailable Columns:")

    print(df.columns.tolist())

    logging.info("Dataset loaded successfully.")

    return df


# ================================================================
# 5. DATA PREPROCESSING
# ================================================================

def preprocess_data(df):

    print("\n[2/10] DATA PREPROCESSING")

    print("-" * 70)

    df = df.copy()

    original_rows = len(df)

    # Standardize column names.

    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
        .str.replace("-", "_", regex=False)
    )

    # Remove duplicate records.

    df.drop_duplicates(inplace=True)

    duplicates_removed = original_rows - len(df)

    print(
        "Duplicate Records Removed:",
        duplicates_removed
    )

    # Convert numeric-looking columns.

    for column in df.columns:

        if df[column].dtype == "object":

            converted = pd.to_numeric(
                df[column].astype(str).str.replace(
                    ",", "", regex=False
                ),
                errors="coerce"
            )

            if converted.notna().mean() > 0.80:

                df[column] = converted

    # Preserve missing-value information before imputation.

    missing_values = df.isnull().sum()

    missing_values.to_csv(
        os.path.join(
            REPORT_DIR,
            "missing_values_before_cleaning.csv"
        )
    )

    # Numeric missing values.

    numeric_columns = df.select_dtypes(
        include=np.number
    ).columns

    for column in numeric_columns:

        median_value = df[column].median()

        if pd.notna(median_value):

            df[column] = df[column].fillna(
                median_value
            )

    # Categorical missing values.

    categorical_columns = df.select_dtypes(
        include=["object", "category"]
    ).columns

    for column in categorical_columns:

        mode = df[column].mode()

        if len(mode) > 0:

            df[column] = df[column].fillna(
                mode.iloc[0]
            )

        else:

            df[column] = df[column].fillna(
                "Unknown"
            )

    output_path = os.path.join(
        PROCESSED_DIR,
        "cleaned_traffic_data.csv"
    )

    df.to_csv(
        output_path,
        index=False
    )

    print("\nPreprocessing completed.")

    print("Remaining Records:", len(df))

    print("Remaining Missing Values:", df.isnull().sum().sum())

    print("Cleaned Dataset:", output_path)

    logging.info("Preprocessing completed.")

    return df


# ================================================================
# 6. AUTOMATIC COLUMN DETECTION
# ================================================================

def detect_columns(df):

    columns = df.columns.tolist()

    # State detection.

    state_candidates = [
        "state",
        "states",
        "state_name",
        "state_location",
        "jurisdiction"
    ]

    state_column = next(
        (
            col for col in state_candidates
            if col in columns
        ),
        None
    )

    # Year detection.

    year_candidates = [
        "year",
        "date_year",
        "calendar_year",
        "crash_year"
    ]

    year_column = next(
        (
            col for col in year_candidates
            if col in columns
        ),
        None
    )

    # Detect year from date column if necessary.

    if year_column is None:

        date_candidates = [
            col for col in columns
            if "date" in col
        ]

        for column in date_candidates:

            try:

                dates = pd.to_datetime(
                    df[column],
                    errors="coerce"
                )

                if dates.notna().mean() > 0.5:

                    df[column + "_year"] = dates.dt.year

                    year_column = column + "_year"

                    break

            except Exception:

                continue

    # Fatality target detection.

    target_candidates = [
        "fatalities",
        "deaths",
        "traffic_deaths",
        "number_of_deaths",
        "total_fatalities",
        "mortality",
        "number_of_fatalities",
        "total_deaths",
        "traffic_fatalities",
        "fatality",
        "total_traffic_deaths",
        "crash_deaths",
        "persons_killed"
    ]

    target_column = next(
        (
            col for col in target_candidates
            if col in columns
        ),
        None
    )

    # Numeric columns.

    numeric_columns = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    return {

        "state": state_column,

        "year": year_column,

        "target": target_column,

        "numeric": numeric_columns

    }


# ================================================================
# 7. DATASET INFORMATION
# ================================================================

def dataset_information(df):

    print("\n[3/10] DATASET INFORMATION")

    print("-" * 70)

    print("\nDataset Shape:")

    print(df.shape)

    print("\nColumn Names:")

    print(df.columns.tolist())

    print("\nDataset Information:")

    df.info()

    print("\nStatistical Summary:")

    print(df.describe(include="all"))

    print("\nMissing Values:")

    print(df.isnull().sum())

    # Save dataset information.

    with open(
        os.path.join(
            REPORT_DIR,
            "dataset_information.txt"
        ),
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "TRAFFIC MORTALITY DATASET INFORMATION\n"
        )

        file.write("=" * 70)

        file.write("\n\n")

        file.write(str(df.describe(include="all")))

        file.write("\n\nMISSING VALUES\n")

        file.write(str(df.isnull().sum()))

    # Save dataset preview.

    df.head(100).to_csv(
        os.path.join(
            REPORT_DIR,
            "dataset_preview.csv"
        ),
        index=False
    )

    logging.info("Dataset information generated.")


# ================================================================
# 8. EXPLORATORY DATA ANALYSIS
# ================================================================

def exploratory_analysis(df):

    print("\n[4/10] EXPLORATORY DATA ANALYSIS")

    print("-" * 70)

    detected = detect_columns(df)

    numeric_columns = detected["numeric"]

    # Missing value visualization.

    missing = pd.read_csv(
        os.path.join(
            REPORT_DIR,
            "missing_values_before_cleaning.csv"
        ),
        index_col=0
    )

    plt.figure(figsize=(14, 6))

    sns.barplot(
        x=missing.index,
        y=missing.iloc[:, 0].values
    )

    plt.xticks(
        rotation=45,
        ha="right"
    )

    plt.title("Missing Values Before Preprocessing")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            GRAPH_DIR,
            "missing_values.png"
        ),
        dpi=300
    )

    plt.close()

    # Distribution analysis.

    for column in numeric_columns[:8]:

        plt.figure(figsize=(10, 5))

        sns.histplot(
            df[column],
            kde=True
        )

        plt.title(
            f"Distribution of {column}"
        )

        plt.tight_layout()

        plt.savefig(
            os.path.join(
                GRAPH_DIR,
                f"distribution_{column}.png"
            ),
            dpi=300
        )

        plt.close()

    # Correlation analysis.

    if len(numeric_columns) >= 2:

        correlation = df[
            numeric_columns
        ].corr()

        plt.figure(figsize=(14, 10))

        sns.heatmap(
            correlation,
            annot=True,
            cmap="coolwarm",
            fmt=".2f"
        )

        plt.title("Correlation Analysis")

        plt.tight_layout()

        plt.savefig(
            os.path.join(
                GRAPH_DIR,
                "correlation_matrix.png"
            ),
            dpi=300
        )

        plt.close()

        correlation.to_csv(
            os.path.join(
                REPORT_DIR,
                "correlation_matrix.csv"
            )
        )

    # Outlier analysis.

    for column in numeric_columns[:8]:

        plt.figure(figsize=(10, 5))

        sns.boxplot(
            x=df[column]
        )

        plt.title(
            f"Outlier Analysis: {column}"
        )

        plt.tight_layout()

        plt.savefig(
            os.path.join(
                GRAPH_DIR,
                f"boxplot_{column}.png"
            ),
            dpi=300
        )

        plt.close()

    print("EDA completed successfully.")

    logging.info("EDA completed.")


# ================================================================
# 9. GEOGRAPHICAL ANALYSIS
# ================================================================

def geographical_analysis(df):

    print("\n[5/10] GEOGRAPHICAL ANALYSIS")

    print("-" * 70)

    detected = detect_columns(df)

    state_column = detected["state"]

    target_column = detected["target"]

    if state_column is None or target_column is None:

        print(
            "Geographical analysis skipped: "
            "State or fatality column unavailable."
        )

        return None

    state_data = (

        df.groupby(state_column)[target_column]

        .sum()

        .sort_values(ascending=False)

    )

    state_data.to_csv(
        os.path.join(
            REPORT_DIR,
            "state_wise_fatalities.csv"
        )
    )

    # Top states.

    top_states = state_data.head(15)

    plt.figure(figsize=(14, 8))

    top_states.sort_values().plot(
        kind="barh"
    )

    plt.title(
        "Top 15 States by Traffic Fatalities"
    )

    plt.xlabel("Total Fatalities")

    plt.ylabel("State")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            GRAPH_DIR,
            "top_15_states.png"
        ),
        dpi=300
    )

    plt.close()

    print("\nTop 15 States:")

    print(top_states)

    logging.info("Geographical analysis completed.")

    return state_data


# ================================================================
# 10. TIME SERIES ANALYSIS
# ================================================================

def time_series_analysis(df):

    print("\n[6/10] TIME SERIES ANALYSIS")

    print("-" * 70)

    detected = detect_columns(df)

    year_column = detected["year"]

    target_column = detected["target"]

    if year_column is None or target_column is None:

        print(
            "Yearly analysis skipped: "
            "Year or fatality column unavailable."
        )

        return None

    yearly_data = (

        df.groupby(year_column)[target_column]

        .sum()

        .sort_index()

    )

    yearly_data.to_csv(
        os.path.join(
            REPORT_DIR,
            "yearly_fatalities.csv"
        )
    )

    plt.figure(figsize=(13, 6))

    plt.plot(
        yearly_data.index,
        yearly_data.values,
        marker="o",
        linewidth=2
    )

    plt.title(
        "Year-wise Traffic Fatality Trends"
    )

    plt.xlabel("Year")

    plt.ylabel("Total Fatalities")

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            GRAPH_DIR,
            "yearly_fatality_trend.png"
        ),
        dpi=300
    )

    plt.close()

    print("\nYearly Fatalities:")

    print(yearly_data)

    logging.info("Time series analysis completed.")

    return yearly_data


# ================================================================
# 11. STATISTICAL ANALYSIS
# ================================================================

def statistical_analysis(df):

    print("\n[7/10] STATISTICAL ANALYSIS")

    print("-" * 70)

    numeric_columns = df.select_dtypes(
        include=np.number
    ).columns

    results = []

    for column in numeric_columns:

        values = df[column].dropna()

        if len(values) < 2:

            continue

        result = {

            "Feature": column,

            "Mean": values.mean(),

            "Median": values.median(),

            "Standard Deviation": values.std(),

            "Variance": values.var(),

            "Minimum": values.min(),

            "Maximum": values.max(),

            "Skewness": values.skew(),

            "Kurtosis": values.kurtosis()

        }

        results.append(result)

    statistical_df = pd.DataFrame(results)

    statistical_df.to_csv(
        os.path.join(
            REPORT_DIR,
            "statistical_analysis.csv"
        ),
        index=False
    )

    print(statistical_df)

    logging.info("Statistical analysis completed.")

    return statistical_df


# ================================================================
# 12. MACHINE LEARNING
# ================================================================

def machine_learning(df):

    print("\n[8/10] MACHINE LEARNING")

    print("-" * 70)

    detected = detect_columns(df)

    target_column = detected["target"]

    if target_column is None:

        print("Fatality target column not found.")

        return None, None, None

    numeric_df = df.select_dtypes(
        include=np.number
    ).copy()

    if target_column not in numeric_df.columns:

        return None, None, None

    X = numeric_df.drop(
        columns=[target_column]
    )

    y = numeric_df[target_column]

    # Remove invalid values.

    valid_rows = y.notna()

    X = X.loc[valid_rows]

    y = y.loc[valid_rows]

    # Remove constant features.

    X = X.loc[
        :,
        X.nunique(dropna=False) > 1
    ]

    if X.shape[1] == 0:

        print("Insufficient predictive features.")

        return None, None, None

    if len(X) < 10:

        print("Dataset too small for reliable evaluation.")

        return None, None, None

    # Remove columns containing only missing values.

    X = X.dropna(
        axis=1,
        how="all"
    )

    if X.empty:

        return None, None, None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    model = Pipeline([

        (
            "imputer",
            SimpleImputer(strategy="median")
        ),

        (
            "scaler",
            StandardScaler()
        ),

        (
            "model",
            RandomForestRegressor(
                n_estimators=200,
                random_state=42,
                n_jobs=-1
            )
        )

    ])

    model.fit(
        X_train,
        y_train
    )

    predictions = model.predict(X_test)

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            predictions
        )
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    print("\nMODEL PERFORMANCE")

    print("MAE:", mae)

    print("RMSE:", rmse)

    print("R2 Score:", r2)

    metrics = pd.DataFrame({

        "Metric": [
            "MAE",
            "RMSE",
            "R2 Score"
        ],

        "Value": [
            mae,
            rmse,
            r2
        ]

    })

    metrics.to_csv(
        os.path.join(
            REPORT_DIR,
            "model_performance.csv"
        ),
        index=False
    )

    # Actual vs predicted.

    prediction_df = pd.DataFrame({

        "Actual": y_test.values,

        "Predicted": predictions

    })

    prediction_df.to_csv(
        os.path.join(
            REPORT_DIR,
            "actual_vs_predicted.csv"
        ),
        index=False
    )

    plt.figure(figsize=(9, 6))

    plt.scatter(
        y_test,
        predictions,
        alpha=0.7
    )

    min_value = min(
        y_test.min(),
        predictions.min()
    )

    max_value = max(
        y_test.max(),
        predictions.max()
    )

    plt.plot(
        [min_value, max_value],
        [min_value, max_value],
        linestyle="--"
    )

    plt.xlabel("Actual Fatalities")

    plt.ylabel("Predicted Fatalities")

    plt.title("Actual vs Predicted Fatalities")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            GRAPH_DIR,
            "actual_vs_predicted.png"
        ),
        dpi=300
    )

    plt.close()

    # Feature importance.

    rf = model.named_steps["model"]

    importance = pd.DataFrame({

        "Feature": X.columns,

        "Importance": rf.feature_importances_

    }).sort_values(
        by="Importance",
        ascending=False
    )

    importance.to_csv(
        os.path.join(
            REPORT_DIR,
            "feature_importance.csv"
        ),
        index=False
    )

    plt.figure(figsize=(12, 7))

    sns.barplot(
        data=importance.head(15),
        x="Importance",
        y="Feature"
    )

    plt.title("Top 15 Important Features")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            GRAPH_DIR,
            "feature_importance.png"
        ),
        dpi=300
    )

    plt.close()

    print("\nFEATURE IMPORTANCE")

    print(importance.head(15))

    logging.info("Machine learning completed.")

    return model, metrics, importance


# ================================================================
# 13. GENERATE PROJECT SUMMARY
# ================================================================

def generate_summary(
    df,
    model,
    metrics
):

    print("\n[9/10] PROJECT SUMMARY")

    print("-" * 70)

    detected = detect_columns(df)

    target = detected["target"]

    summary = []

    summary.append(
        "REDUCING TRAFFIC MORTALITY IN THE USA"
    )

    summary.append("=" * 70)

    summary.append(
        f"Total Records: {len(df)}"
    )

    summary.append(
        f"Total Features: {len(df.columns)}"
    )

    summary.append(
        f"Numeric Features: {len(detected['numeric'])}"
    )

    summary.append(
        f"State Column: {detected['state']}"
    )

    summary.append(
        f"Year Column: {detected['year']}"
    )

    summary.append(
        f"Target Column: {target}"
    )

    if target is not None:

        summary.append(
            f"Total Fatalities: {df[target].sum():,.0f}"
        )

        summary.append(
            f"Average Fatalities: {df[target].mean():,.2f}"
        )

    if metrics is not None:

        summary.append("\nMODEL PERFORMANCE")

        summary.append(
            metrics.to_string(index=False)
        )

    summary.append("\nOUTPUT DIRECTORIES")

    summary.append(GRAPH_DIR)

    summary.append(REPORT_DIR)

    summary.append(DASHBOARD_DIR)

    summary_text = "\n".join(summary)

    print(summary_text)

    with open(
        os.path.join(
            REPORT_DIR,
            "project_summary.txt"
        ),
        "w",
        encoding="utf-8"
    ) as file:

        file.write(summary_text)

    logging.info("Project summary generated.")

    return summary_text


# ================================================================
# 14. CREATE INTERACTIVE DASHBOARD
# ================================================================

def create_dashboard(
    df,
    metrics=None,
    importance=None,
    statistical_df=None
):

    print("\n[10/10] CREATING INTERACTIVE DASHBOARD")

    print("-" * 70)

    detected = detect_columns(df)

    state_column = detected["state"]

    year_column = detected["year"]

    target_column = detected["target"]

    numeric_columns = detected["numeric"]

    dashboard_file = os.path.join(
        DASHBOARD_DIR,
        "traffic_mortality_dashboard.html"
    )

    figures = []

    # ============================================================
    # FIGURE 1: YEARLY TREND
    # ============================================================

    if year_column and target_column:

        yearly = (

            df.groupby(year_column)[target_column]

            .sum()

            .reset_index()

            .sort_values(year_column)

        )

        fig = px.line(

            yearly,

            x=year_column,

            y=target_column,

            markers=True,

            title="Yearly Traffic Fatality Trends",

            template="plotly_white"

        )

        fig.update_traces(
            line=dict(width=3)
        )

        fig.update_layout(
            height=450,
            hovermode="x unified"
        )

        figures.append(
            ("Yearly Fatality Trends", fig)
        )

    # ============================================================
    # FIGURE 2: STATE ANALYSIS
    # ============================================================

    if state_column and target_column:

        state_data = (

            df.groupby(state_column)[target_column]

            .sum()

            .reset_index()

            .sort_values(
                by=target_column,
                ascending=False
            )

            .head(15)

        )

        fig = px.bar(

            state_data,

            x=target_column,

            y=state_column,

            orientation="h",

            color=target_column,

            color_continuous_scale="Blues",

            title="Top 15 States by Traffic Fatalities"

        )

        fig.update_layout(
            height=550,
            yaxis=dict(autorange="reversed")
        )

        figures.append(
            ("Geographical Analysis", fig)
        )

    # ============================================================
    # FIGURE 3: CORRELATION ANALYSIS
    # ============================================================

    if len(numeric_columns) >= 2:

        corr = df[
            numeric_columns
        ].corr()

        fig = px.imshow(

            corr,

            text_auto=".2f",

            color_continuous_scale="RdBu_r",

            aspect="auto",

            title="Feature Correlation Heatmap"

        )

        fig.update_layout(
            height=650
        )

        figures.append(
            ("Correlation Analysis", fig)
        )

    # ============================================================
    # FIGURE 4: FATALITY DISTRIBUTION
    # ============================================================

    if target_column:

        fig = px.histogram(

            df,

            x=target_column,

            nbins=30,

            marginal="box",

            title="Traffic Fatality Distribution",

            color_discrete_sequence=["#2563eb"]

        )

        fig.update_layout(
            height=450
        )

        figures.append(
            ("Fatality Distribution", fig)
        )

    # ============================================================
    # FIGURE 5: FEATURE RELATIONSHIP
    # ============================================================

    if len(numeric_columns) >= 2:

        feature_x = numeric_columns[0]

        feature_y = numeric_columns[1]

        fig = px.scatter(

            df,

            x=feature_x,

            y=feature_y,

            color=(
                state_column
                if state_column
                else None
            ),

            title="Feature Relationship Analysis",

            opacity=0.7

        )

        fig.update_layout(
            height=500
        )

        figures.append(
            ("Feature Relationship", fig)
        )

    # ============================================================
    # FIGURE 6: MACHINE LEARNING FEATURE IMPORTANCE
    # ============================================================

    if importance is not None and not importance.empty:

        fig = px.bar(

            importance.head(15).sort_values(
                "Importance"
            ),

            x="Importance",

            y="Feature",

            orientation="h",

            color="Importance",

            color_continuous_scale="Viridis",

            title="Top 15 Important Predictive Features"

        )

        fig.update_layout(
            height=550
        )

        figures.append(
            ("Machine Learning Feature Importance", fig)
        )

    # ============================================================
    # FIGURE 7: ACTUAL VS PREDICTED
    # ============================================================

    prediction_file = os.path.join(
        REPORT_DIR,
        "actual_vs_predicted.csv"
    )

    if os.path.exists(prediction_file):

        prediction_df = pd.read_csv(
            prediction_file
        )

        fig = px.scatter(

            prediction_df,

            x="Actual",

            y="Predicted",

            title="Actual vs Predicted Fatalities",

            opacity=0.7

        )

        min_value = min(
            prediction_df["Actual"].min(),
            prediction_df["Predicted"].min()
        )

        max_value = max(
            prediction_df["Actual"].max(),
            prediction_df["Predicted"].max()
        )

        fig.add_shape(

            type="line",

            x0=min_value,

            y0=min_value,

            x1=max_value,

            y1=max_value,

            line=dict(
                dash="dash",
                color="red"
            )

        )

        fig.update_layout(
            height=450
        )

        figures.append(
            ("Model Prediction Analysis", fig)
        )

    # ============================================================
    # DASHBOARD HEADER
    # ============================================================

    html = """

<!DOCTYPE html>

<html lang="en">

<head>

<meta charset="UTF-8">

<meta name="viewport"
content="width=device-width, initial-scale=1.0">

<title>USA Traffic Mortality Analytics Dashboard</title>

<style>

* {
    box-sizing: border-box;
}

body {

    margin: 0;

    font-family: Arial, Helvetica, sans-serif;

    background: #f1f5f9;

    color: #1e293b;

}

header {

    background: linear-gradient(
        120deg,
        #0f172a,
        #1d4ed8,
        #0284c7
    );

    color: white;

    padding: 45px 25px;

    text-align: center;

}

header h1 {

    font-size: 34px;

    margin-bottom: 12px;

}

header p {

    font-size: 16px;

    opacity: 0.9;

}

.container {

    max-width: 1500px;

    margin: auto;

    padding: 30px;

}

.section-title {

    margin-top: 35px;

    margin-bottom: 20px;

    font-size: 23px;

    color: #0f172a;

    border-left: 5px solid #2563eb;

    padding-left: 12px;

}

.cards {

    display: grid;

    grid-template-columns:
    repeat(auto-fit, minmax(210px, 1fr));

    gap: 20px;

}

.card {

    background: white;

    padding: 25px;

    border-radius: 14px;

    box-shadow: 0 5px 18px rgba(0,0,0,0.06);

    transition: 0.3s;

}

.card:hover {

    transform: translateY(-5px);

    box-shadow: 0 8px 25px rgba(0,0,0,0.10);

}

.card h3 {

    font-size: 14px;

    color: #64748b;

}

.card h2 {

    font-size: 28px;

    color: #2563eb;

    margin-bottom: 0;

}

.chart {

    background: white;

    padding: 20px;

    margin-top: 25px;

    border-radius: 14px;

    box-shadow: 0 5px 18px rgba(0,0,0,0.06);

}

.table-container {

    background: white;

    padding: 20px;

    margin-top: 25px;

    border-radius: 14px;

    overflow-x: auto;

    box-shadow: 0 5px 18px rgba(0,0,0,0.06);

}

table {

    width: 100%;

    border-collapse: collapse;

    font-size: 14px;

}

th {

    background: #1e40af;

    color: white;

    padding: 13px;

    text-align: left;

}

td {

    padding: 11px;

    border-bottom: 1px solid #e2e8f0;

}

tr:hover {

    background: #eff6ff;

}

.search-box {

    padding: 12px;

    width: 100%;

    border: 1px solid #cbd5e1;

    border-radius: 7px;

    margin-bottom: 15px;

}

footer {

    margin-top: 50px;

    padding: 30px;

    text-align: center;

    background: #0f172a;

    color: white;

}

@media(max-width:768px) {

    .container {

        padding: 15px;

    }

    header h1 {

        font-size: 24px;

    }

}

</style>

</head>

<body>

<header>

<h1>USA TRAFFIC MORTALITY ANALYTICS</h1>

<p>Comprehensive Data Analytics and Machine Learning Dashboard</p>

<p>Reducing Traffic Mortality in the United States</p>

</header>

<div class="container">

<h2 class="section-title">PROJECT OVERVIEW</h2>

<div class="cards">

"""

    # ============================================================
    # KPI CARDS
    # ============================================================

    total_records = len(df)

    total_features = len(df.columns)

    html += f"""

<div class="card">

<h3>Total Records</h3>

<h2>{total_records:,}</h2>

</div>

<div class="card">

<h3>Total Features</h3>

<h2>{total_features:,}</h2>

</div>

<div class="card">

<h3>Numerical Features</h3>

<h2>{len(numeric_columns):,}</h2>

</div>

"""

    if target_column:

        total_fatalities = df[target_column].sum()

        average_fatalities = df[target_column].mean()

        html += f"""

<div class="card">

<h3>Total Traffic Fatalities</h3>

<h2>{total_fatalities:,.0f}</h2>

</div>

<div class="card">

<h3>Average Fatalities</h3>

<h2>{average_fatalities:,.2f}</h2>

</div>

"""

    html += """

</div>

<h2 class="section-title">DATASET INFORMATION</h2>

<div class="table-container">

<h3>Dataset Preview</h3>

<input
type="text"
id="datasetSearch"
class="search-box"
placeholder="Search dataset records..."
onkeyup="searchTable('datasetSearch','datasetTable')"
>

<table id="datasetTable">

<thead>

<tr>

"""

    # Dataset table headers.

    for column in df.columns:

        html += f"<th>{column}</th>"

    html += """

</tr>

</thead>

<tbody>

"""

    # Display first 100 rows.

    preview = df.head(100)

    for _, row in preview.iterrows():

        html += "<tr>"

        for value in row:

            html += f"<td>{value}</td>"

        html += "</tr>"

    html += """

</tbody>

</table>

</div>

<h2 class="section-title">ANALYTICAL VISUALIZATIONS</h2>

"""

    # ============================================================
    # DISPLAY ALL PLOTLY FIGURES
    # ============================================================

    for index, (title, fig) in enumerate(figures):

        html += f"""

<div class="chart">

<h3>{title}</h3>

<div id="chart{index}"
style="width:100%;height:480px;">
</div>

</div>

"""

    # ============================================================
    # STATISTICAL ANALYSIS TABLE
    # ============================================================

    if statistical_df is not None and not statistical_df.empty:

        html += """

<h2 class="section-title">STATISTICAL ANALYSIS</h2>

<div class="table-container">

<input
type="text"
id="statisticsSearch"
class="search-box"
placeholder="Search statistical results..."
onkeyup="searchTable('statisticsSearch','statisticsTable')"
>

<table id="statisticsTable">

<thead>

<tr>

"""

        for column in statistical_df.columns:

            html += f"<th>{column}</th>"

        html += "</tr></thead><tbody>"

        for _, row in statistical_df.iterrows():

            html += "<tr>"

            for value in row:

                html += f"<td>{value}</td>"

            html += "</tr>"

        html += "</tbody></table></div>"

    # ============================================================
    # MACHINE LEARNING PERFORMANCE
    # ============================================================

    if metrics is not None:

        html += """

<h2 class="section-title">MACHINE LEARNING PERFORMANCE</h2>

<div class="cards">

"""

        for _, row in metrics.iterrows():

            html += f"""

<div class="card">

<h3>{row['Metric']}</h3>

<h2>{row['Value']:.4f}</h2>

</div>

"""

        html += "</div>"

    # ============================================================
    # FEATURE IMPORTANCE TABLE
    # ============================================================

    if importance is not None and not importance.empty:

        html += """

<h2 class="section-title">FEATURE IMPORTANCE RESULTS</h2>

<div class="table-container">

<table>

<thead>

<tr>

<th>Feature</th>

<th>Importance</th>

</tr>

</thead>

<tbody>

"""

        for _, row in importance.head(15).iterrows():

            html += f"""

<tr>

<td>{row['Feature']}</td>

<td>{row['Importance']:.6f}</td>

</tr>

"""

        html += """

</tbody>

</table>

</div>

"""

    # ============================================================
    # DASHBOARD FOOTER
    # ============================================================

    html += """

</div>

<footer>

<h3>USA TRAFFIC MORTALITY ANALYTICS PROJECT</h3>

<p>

Data Analytics | Statistical Analysis |
Machine Learning | Road Safety Research

</p>

<p>

Interactive Data-Driven Traffic Safety Dashboard

</p>

</footer>

<script>

function searchTable(inputId, tableId) {

    var input = document.getElementById(inputId);

    var filter = input.value.toUpperCase();

    var table = document.getElementById(tableId);

    var rows = table.getElementsByTagName("tr");

    for (var i = 1; i < rows.length; i++) {

        var text = rows[i].textContent || rows[i].innerText;

        rows[i].style.display =
            text.toUpperCase().indexOf(filter) > -1
            ? ""
            : "none";

    }

}

</script>

"""

    # ============================================================
    # EMBED PLOTLY JAVASCRIPT AND CHART DATA
    # ============================================================

    for index, (title, fig) in enumerate(figures):

        plot_html = pio.to_html(

            fig,

            full_html=False,

            include_plotlyjs=(
                "inline" if index == 0 else False
            ),

            div_id=f"chart{index}",

            config={

                "responsive": True,

                "displayModeBar": True,

                "displaylogo": False

            }

        )

        html += plot_html

    html += """

</body>

</html>

"""

    # ============================================================
    # SAVE DASHBOARD
    # ============================================================

    with open(
        dashboard_file,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(html)

    print("\nDashboard generated successfully.")

    print("\nDashboard location:")

    print(dashboard_file)

    print("\nTotal Visualizations:", len(figures))

    logging.info("Interactive dashboard generated successfully.")

    return dashboard_file


# ================================================================
# 15. MAIN EXECUTION
# ================================================================

def main():

    print("\n")

    print("=" * 80)

    print("REDUCING TRAFFIC MORTALITY IN THE USA")

    print("COMPLETE DATA ANALYTICS AND MACHINE LEARNING PROJECT")

    print("=" * 80)

    try:

        # STEP 1: DATA COLLECTION

        df = load_dataset()

        # STEP 2: PREPROCESSING

        df = preprocess_data(df)

        # STEP 3: DATASET INFORMATION

        dataset_information(df)

        # STEP 4: EXPLORATORY ANALYSIS

        exploratory_analysis(df)

        # STEP 5: GEOGRAPHICAL ANALYSIS

        state_data = geographical_analysis(df)

        # STEP 6: TIME SERIES ANALYSIS

        yearly_data = time_series_analysis(df)

        # STEP 7: STATISTICAL ANALYSIS

        statistical_df = statistical_analysis(df)

        # STEP 8: MACHINE LEARNING

        model, metrics, importance = machine_learning(df)

        # STEP 9: PROJECT SUMMARY

        generate_summary(
            df,
            model,
            metrics
        )

        # STEP 10: INTERACTIVE DASHBOARD

        dashboard = create_dashboard(
            df,
            metrics,
            importance,
            statistical_df
        )

        # ========================================================
        # PROJECT COMPLETION
        # ========================================================

        print("\n")

        print("=" * 80)

        print("PROJECT EXECUTION COMPLETED SUCCESSFULLY")

        print("=" * 80)

        print("\nDashboard:")

        print(dashboard)

        print("\nGraphs:")

        print(GRAPH_DIR)

        print("\nReports:")

        print(REPORT_DIR)

        print("\nProcessed Dataset:")

        print(PROCESSED_DIR)

        print("\nOpening Interactive Dashboard...")

        # Open dashboard automatically.

        webbrowser.open_new_tab(
            os.path.abspath(dashboard)
        )

        print("\nDashboard opened successfully.")

        logging.info(
            "Complete project execution successful."
        )

    except Exception as error:

        logging.exception(
            "Project execution failed."
        )

        print("\nPROJECT EXECUTION ERROR")

        print("-" * 60)

        print(str(error))

        print("\nCheck the project log file:")

        print(
            os.path.join(
                LOG_DIR,
                "project.log"
            )
        )


# ================================================================
# 16. PROGRAM ENTRY POINT
# ================================================================

if __name__ == "__main__":

    main()
