import sys
from pathlib import Path

# =====================================================
# PROJECT DIRECTORY CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

# Add project directory to Python search path
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))


# =====================================================
# IMPORT PROJECT MODULES
# =====================================================

from modules.data_collection import load_dataset

from modules.preprocessing import preprocess_data

from modules.exploratory_analysis import perform_eda

from modules.statistical_analysis import perform_statistical_analysis

from modules.geographical_analysis import perform_geographical_analysis

from models.model_training import train_model


# =====================================================
# DIRECTORY CONFIGURATION
# =====================================================

PROCESSED_DIR = BASE_DIR / "dataset" / "processed"

PROCESSED_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =====================================================
# MAIN EXECUTION
# =====================================================

def main():

    print("\n" + "=" * 65)

    print("REDUCING TRAFFIC MORTALITY IN THE USA")

    print("=" * 65)

    # 1. DATA COLLECTION

    print("\n[1/6] DATA COLLECTION")

    df = load_dataset()

    # 2. PREPROCESSING

    print("\n[2/6] DATA PREPROCESSING")

    df = preprocess_data(df)

    # 3. GEOGRAPHICAL ANALYSIS

    print("\n[3/6] GEOGRAPHICAL ANALYSIS")

    df = perform_geographical_analysis(df)

    # 4. EXPLORATORY DATA ANALYSIS

    print("\n[4/6] EXPLORATORY DATA ANALYSIS")

    perform_eda(df)

    # 5. STATISTICAL ANALYSIS

    print("\n[5/6] STATISTICAL ANALYSIS")

    perform_statistical_analysis(df)

    # 6. MACHINE LEARNING

    print("\n[6/6] MACHINE LEARNING")

    train_model(df)

    # SAVE PROCESSED DATA

    output_file = (
        PROCESSED_DIR /
        "fars_processed.csv"
    )

    df.to_csv(
        output_file,
        index=False
    )

    # COMPLETION

    print("\n" + "=" * 65)

    print("PROJECT EXECUTION COMPLETED SUCCESSFULLY")

    print("=" * 65)

    print("\nProcessed Dataset:", output_file)

    print("\nTo launch the dashboard, execute:")

    print("streamlit run dashboard.py")


# =====================================================
# PROGRAM ENTRY POINT
# =====================================================

if __name__ == "__main__":

    main()
