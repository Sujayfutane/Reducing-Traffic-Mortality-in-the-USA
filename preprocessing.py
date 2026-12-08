import pandas as pd
import numpy as np


def preprocess_data(df):

    print("\nStarting Data Preprocessing...")

    df = df.copy()

    df.columns = [
        col.strip().upper()
        for col in df.columns
    ]

    # Remove duplicate records

    df.drop_duplicates(
        inplace=True
    )

    # Replace infinite values

    df.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True
    )

    # Remove completely empty columns

    df.dropna(
        axis=1,
        how="all",
        inplace=True
    )

    # State mapping

    state_mapping = {

        1: "Alabama",
        2: "Alaska",
        4: "Arizona",
        5: "Arkansas",
        6: "California",
        8: "Colorado",
        9: "Connecticut",
        10: "Delaware",
        11: "District of Columbia",
        12: "Florida",
        13: "Georgia",
        15: "Hawaii",
        16: "Idaho",
        17: "Illinois",
        18: "Indiana",
        19: "Iowa",
        20: "Kansas",
        21: "Kentucky",
        22: "Louisiana",
        23: "Maine",
        24: "Maryland",
        25: "Massachusetts",
        26: "Michigan",
        27: "Minnesota",
        28: "Mississippi",
        29: "Missouri",
        30: "Montana",
        31: "Nebraska",
        32: "Nevada",
        33: "New Hampshire",
        34: "New Jersey",
        35: "New Mexico",
        36: "New York",
        37: "North Carolina",
        38: "North Dakota",
        39: "Ohio",
        40: "Oklahoma",
        41: "Oregon",
        42: "Pennsylvania",
        44: "Rhode Island",
        45: "South Carolina",
        46: "South Dakota",
        47: "Tennessee",
        48: "Texas",
        49: "Utah",
        50: "Vermont",
        51: "Virginia",
        53: "Washington",
        54: "West Virginia",
        55: "Wisconsin",
        56: "Wyoming"

    }

    if "STATE" in df.columns:

        df["STATE_NAME"] = (
            pd.to_numeric(
                df["STATE"],
                errors="coerce"
            )
            .map(state_mapping)
        )

    # Date feature

    date_columns = [
        "YEAR",
        "MONTH",
        "DAY"
    ]

    if all(col in df.columns for col in date_columns):

        df["CRASH_DATE"] = pd.to_datetime(
            dict(
                year=df["YEAR"],
                month=df["MONTH"],
                day=df["DAY"]
            ),
            errors="coerce"
        )

    # Time feature

    if "HOUR" in df.columns:

        df["TIME_PERIOD"] = pd.cut(
            pd.to_numeric(
                df["HOUR"],
                errors="coerce"
            ),
            bins=[-1, 5, 11, 17, 23],
            labels=[
                "Night",
                "Morning",
                "Afternoon",
                "Evening"
            ]
        )

    # Weekend feature

    if "DAY_WEEK" in df.columns:

        df["IS_WEEKEND"] = (
            pd.to_numeric(
                df["DAY_WEEK"],
                errors="coerce"
            ).isin([1, 7])
        )

    # Coordinates

    for column in ["LATITUDE", "LONGITUD"]:

        if column in df.columns:

            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            )

    print("\nPreprocessing Completed!")

    print("Final Shape:", df.shape)

    return df