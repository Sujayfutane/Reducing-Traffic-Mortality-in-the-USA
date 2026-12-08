import os
import zipfile
import requests
import pandas as pd

from pathlib import Path


# =====================================================
# PROJECT PATH CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "dataset" / "raw"

PROCESSED_DIR = BASE_DIR / "dataset" / "processed"

RAW_DIR.mkdir(parents=True, exist_ok=True)

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# OFFICIAL NHTSA DATASET
# =====================================================

DATA_URL = (
    "https://static.nhtsa.gov/nhtsa/downloads/"
    "FARS/2023/National/FARS2023NationalCSV.zip"
)

ZIP_PATH = RAW_DIR / "FARS2023NationalCSV.zip"

EXTRACT_DIR = RAW_DIR / "extracted"


# =====================================================
# DOWNLOAD DATASET
# =====================================================

def download_dataset():

    print("\nDownloading NHTSA FARS 2023 Dataset...")

    if ZIP_PATH.exists() and zipfile.is_zipfile(ZIP_PATH):

        print("Dataset ZIP already exists.")

        return ZIP_PATH

    try:

        response = requests.get(
            DATA_URL,
            stream=True,
            timeout=180
        )

        response.raise_for_status()

        with open(ZIP_PATH, "wb") as file:

            for chunk in response.iter_content(
                chunk_size=1024 * 1024
            ):

                if chunk:

                    file.write(chunk)

        if not zipfile.is_zipfile(ZIP_PATH):

            raise ValueError(
                "Downloaded file is not a valid ZIP archive."
            )

        print("Dataset downloaded successfully.")

        return ZIP_PATH

    except Exception as error:

        if ZIP_PATH.exists():
            ZIP_PATH.unlink()

        raise RuntimeError(
            f"Dataset download failed: {error}"
        )


# =====================================================
# EXTRACT DATASET
# =====================================================

def extract_dataset(zip_path):

    print("\nExtracting FARS Dataset...")

    EXTRACT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with zipfile.ZipFile(zip_path, "r") as archive:

        archive.extractall(EXTRACT_DIR)

    print("Dataset extraction completed.")

    return EXTRACT_DIR


# =====================================================
# FIND ACCIDENT CSV
# =====================================================

def find_accident_file():

    csv_files = list(
        EXTRACT_DIR.rglob("*.csv")
    )

    accident_files = [
        file for file in csv_files
        if file.stem.upper() == "ACCIDENT"
    ]

    if not accident_files:

        raise FileNotFoundError(
            "ACCIDENT.csv was not found in the extracted dataset."
        )

    return accident_files[0]


# =====================================================
# LOAD DATASET
# =====================================================

def load_dataset():

    download_dataset()

    extract_dataset(ZIP_PATH)

    accident_file = find_accident_file()

    print("\nLoading Accident Dataset...")

    df = pd.read_csv(
        accident_file,
        low_memory=False
    )

    print("\nDataset Loaded Successfully!")

    print("Shape:", df.shape)

    print("\nAvailable Columns:")

    print(df.columns.tolist())

    output_path = RAW_DIR / "fars_raw.csv"

    df.to_csv(
        output_path,
        index=False
    )

    return df


if __name__ == "__main__":

    dataset = load_dataset()

    print(dataset.head())