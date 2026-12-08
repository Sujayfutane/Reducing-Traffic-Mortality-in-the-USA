import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent

GRAPH_DIR = BASE_DIR / "outputs" / "graphs"

GRAPH_DIR.mkdir(
    parents=True,
    exist_ok=True
)


def perform_eda(df):

    print("\nStarting Exploratory Data Analysis...")

    sns.set_theme(
        style="whitegrid",
        palette="viridis"
    )

    # ==============================================
    # 1. STATE-WISE CRASH ANALYSIS
    # ==============================================

    if "STATE_NAME" in df.columns:

        state_data = (
            df["STATE_NAME"]
            .value_counts()
            .head(15)
        )

        plt.figure(figsize=(14, 7))

        sns.barplot(
            x=state_data.values,
            y=state_data.index
        )

        plt.title(
            "Top 15 States by Fatal Crashes",
            fontsize=16
        )

        plt.xlabel("Fatal Crashes")

        plt.ylabel("State")

        plt.tight_layout()

        plt.savefig(
            GRAPH_DIR / "state_wise_crashes.png",
            dpi=300
        )

        plt.close()

    # ==============================================
    # 2. MONTHLY CRASH ANALYSIS
    # ==============================================

    if "MONTH" in df.columns:

        monthly_data = (
            df["MONTH"]
            .value_counts()
            .sort_index()
        )

        plt.figure(figsize=(12, 6))

        sns.lineplot(
            x=monthly_data.index,
            y=monthly_data.values,
            marker="o",
            linewidth=2
        )

        plt.title(
            "Monthly Fatal Crash Distribution"
        )

        plt.xlabel("Month")

        plt.ylabel("Fatal Crashes")

        plt.xticks(range(1, 13))

        plt.tight_layout()

        plt.savefig(
            GRAPH_DIR / "monthly_crashes.png",
            dpi=300
        )

        plt.close()

    # ==============================================
    # 3. WEATHER ANALYSIS
    # ==============================================

    if "WEATHER" in df.columns:

        weather_data = (
            df["WEATHER"]
            .value_counts()
            .head(10)
        )

        plt.figure(figsize=(12, 6))

        sns.barplot(
            x=weather_data.values,
            y=weather_data.index
        )

        plt.title(
            "Fatal Crashes by Weather Conditions"
        )

        plt.xlabel("Number of Crashes")

        plt.tight_layout()

        plt.savefig(
            GRAPH_DIR / "weather_analysis.png",
            dpi=300
        )

        plt.close()

    # ==============================================
    # 4. LIGHTING ANALYSIS
    # ==============================================

    if "LGT_COND" in df.columns:

        lighting_data = (
            df["LGT_COND"]
            .value_counts()
        )

        plt.figure(figsize=(10, 6))

        sns.barplot(
            x=lighting_data.index.astype(str),
            y=lighting_data.values
        )

        plt.title(
            "Fatal Crashes by Lighting Conditions"
        )

        plt.xlabel("Lighting Condition Code")

        plt.ylabel("Fatal Crashes")

        plt.tight_layout()

        plt.savefig(
            GRAPH_DIR / "lighting_analysis.png",
            dpi=300
        )

        plt.close()

    print("\nEDA Completed Successfully!")

    print("Graphs saved in:", GRAPH_DIR)