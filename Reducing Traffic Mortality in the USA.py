import requests
import pandas as pd


# ==========================================
# FARS 2023 DATA SOURCE
# ==========================================

DATA_URL = (
    "https://services.arcgis.com/xOi1kZaI0eWDREZv/"
    "ArcGIS/rest/services/"
    "NTAD_Fatality_Analysis_Reporting_System_FinalRelease_Accidents/"
    "FeatureServer/0/query"
)


def load_taxi_dataset():

    print("\nLoading USA Traffic Fatality Dataset...")

    records = []
    offset = 0

    while True:

        params = {
            "where": "1=1",
            "outFields": "*",
            "returnGeometry": "false",
            "f": "json",
            "resultOffset": offset,
            "resultRecordCount": 2000
        }

        response = requests.get(
            DATA_URL,
            params=params,
            timeout=120
        )

        response.raise_for_status()

        result = response.json()

        if "error" in result:
            raise RuntimeError(result["error"])

        features = result.get("features", [])

        if not features:
            break

        for feature in features:
            records.append(feature["attributes"])

        print("Records downloaded:", len(records))

        offset += len(features)

        if not result.get("exceededTransferLimit", False):
            break

    df = pd.DataFrame(records)

    if df.empty:
        raise ValueError("No records downloaded.")

    print("\nDataset Successfully Loaded!")
    print("Dataset Shape:", df.shape)

    return df