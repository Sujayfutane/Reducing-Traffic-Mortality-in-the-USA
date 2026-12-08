import pandas as pd

from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler


def perform_geographical_analysis(df):

    print("\nStarting Geographical Analysis...")

    required = [
        "LATITUDE",
        "LONGITUD"
    ]

    if not all(
        col in df.columns
        for col in required
    ):

        print("Geographical columns unavailable.")

        return df

    geo_df = df[
        required
    ].copy()

    geo_df = geo_df.dropna()

    geo_df = geo_df[
        geo_df["LATITUDE"].between(-90, 90)
        &
        geo_df["LONGITUD"].between(-180, 180)
    ]

    if len(geo_df) < 10:

        print("Insufficient geographical records.")

        return df

    coordinates = geo_df[
        ["LATITUDE", "LONGITUD"]
    ].values

    # DBSCAN uses latitude/longitude in radians.

    import numpy as np

    coordinates_rad = np.radians(
        coordinates
    )

    model = DBSCAN(
        eps=0.05,
        min_samples=5,
        metric="haversine",
        algorithm="ball_tree"
    )

    geo_df["HOTSPOT"] = model.fit_predict(
        coordinates_rad
    )

    df = df.copy()

    df["HOTSPOT"] = -1

    df.loc[
        geo_df.index,
        "HOTSPOT"
    ] = geo_df["HOTSPOT"]

    print("\nHotspot Analysis Completed!")

    print(
        "Clusters identified:",
        len(set(model.labels_)) -
        (1 if -1 in model.labels_ else 0)
    )

    return df