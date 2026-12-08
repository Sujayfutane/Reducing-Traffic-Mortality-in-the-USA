import pandas as pd


def perform_statistical_analysis(df):

    print("\n" + "=" * 60)

    print("STATISTICAL ANALYSIS")

    print("=" * 60)

    print("\nTotal Fatal Crashes:")

    print(len(df))

    if "FATALS" in df.columns:

        print("\nTotal Fatalities:")

        print(
            pd.to_numeric(
                df["FATALS"],
                errors="coerce"
            ).sum()
        )

    if "STATE_NAME" in df.columns:

        print("\nTop 10 States:")

        print(
            df["STATE_NAME"]
            .value_counts()
            .head(10)
        )

    if "MONTH" in df.columns:

        print("\nMonthly Crash Distribution:")

        print(
            df["MONTH"]
            .value_counts()
            .sort_index()
        )

    if "WEATHER" in df.columns:

        print("\nWeather Analysis:")

        print(
            df["WEATHER"]
            .value_counts()
        )

    if "LGT_COND" in df.columns:

        print("\nLighting Analysis:")

        print(
            df["LGT_COND"]
            .value_counts()
        )

    print("\nStatistical Analysis Completed!")