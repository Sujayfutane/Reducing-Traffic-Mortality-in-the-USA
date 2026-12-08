import streamlit as st

import pandas as pd

import numpy as np

import plotly.express as px

import plotly.graph_objects as go

from pathlib import Path

from modules.visualization import (
    create_state_chart,
    create_monthly_chart,
    create_weather_chart
)


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(

    page_title="USA Traffic Mortality Analytics",

    page_icon="🚦",

    layout="wide",

    initial_sidebar_state="expanded"

)


# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""

<style>

.stApp {

    background-color: #0E1117;

    color: white;

}

[data-testid="stSidebar"] {

    background-color: #161B22;

}

.main-title {

    font-size: 36px;

    font-weight: 800;

    color: #58A6FF;

}

.subtitle {

    font-size: 16px;

    color: #AAB7C4;

}

.metric-card {

    background: linear-gradient(
        135deg,
        #1F2937,
        #111827
    );

    padding: 22px;

    border-radius: 14px;

    border: 1px solid #30363D;

    text-align: center;

}

.metric-label {

    font-size: 14px;

    color: #9CA3AF;

}

.metric-value {

    font-size: 29px;

    font-weight: bold;

    color: #58A6FF;

}

.section-title {

    font-size: 23px;

    font-weight: 700;

    color: #58A6FF;

    padding-bottom: 10px;

}

div[data-testid="stMetric"] {

    background: #161B22;

    padding: 15px;

    border-radius: 12px;

    border: 1px solid #30363D;

}

</style>

""", unsafe_allow_html=True)


# =====================================================
# PROJECT PATH
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = (
    BASE_DIR /
    "dataset" /
    "processed" /
    "fars_processed.csv"
)


# =====================================================
# LOAD DATA
# =====================================================

@st.cache_data

def load_data():

    return pd.read_csv(
        DATA_PATH,
        low_memory=False
    )


# =====================================================
# HEADER
# =====================================================

st.markdown(

    '<div class="main-title">'
    '🚦 USA TRAFFIC MORTALITY ANALYTICS'
    '</div>',

    unsafe_allow_html=True

)

st.markdown(

    '<div class="subtitle">'
    'Intelligent Road Safety Monitoring and '
    'Fatal Crash Analysis Platform | FARS 2023'
    '</div>',

    unsafe_allow_html=True

)

st.markdown("---")


# =====================================================
# CHECK DATA
# =====================================================

if not DATA_PATH.exists():

    st.error(
        "Processed dataset not found. "
        "Please execute main.py first."
    )

    st.stop()


df = load_data()


# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.title("🚦 Navigation")

st.sidebar.markdown(
    "### Dashboard Controls"
)

st.sidebar.info(
    "Analyze US fatal motor vehicle crashes."
)


# STATE FILTER

if "STATE_NAME" in df.columns:

    states = sorted(
        df["STATE_NAME"]
        .dropna()
        .unique()
        .tolist()
    )

    selected_states = st.sidebar.multiselect(

        "Select States",

        states,

        default=states

    )

    filtered_df = df[
        df["STATE_NAME"].isin(
            selected_states
        )
    ]

else:

    filtered_df = df.copy()


# MONTH FILTER

if "MONTH" in filtered_df.columns:

    months = sorted(
        filtered_df["MONTH"]
        .dropna()
        .unique()
        .tolist()
    )

    selected_months = st.sidebar.multiselect(

        "Select Months",

        months,

        default=months

    )

    filtered_df = filtered_df[
        filtered_df["MONTH"].isin(
            selected_months
        )
    ]


# =====================================================
# KPI SECTION
# =====================================================

st.markdown(

    '<div class="section-title">'
    '📊 National Traffic Safety Overview'
    '</div>',

    unsafe_allow_html=True

)

total_crashes = len(filtered_df)

total_fatalities = (

    pd.to_numeric(
        filtered_df["FATALS"],
        errors="coerce"
    ).sum()

    if "FATALS" in filtered_df.columns

    else 0

)

total_states = (

    filtered_df["STATE_NAME"].nunique()

    if "STATE_NAME" in filtered_df.columns

    else 0

)

avg_fatalities = (

    total_fatalities / total_crashes

    if total_crashes > 0

    else 0

)


col1, col2, col3, col4 = st.columns(4)


with col1:

    st.metric(

        "Total Fatal Crashes",

        f"{total_crashes:,}"

    )


with col2:

    st.metric(

        "Total Fatalities",

        f"{int(total_fatalities):,}"

    )


with col3:

    st.metric(

        "States Covered",

        total_states

    )


with col4:

    st.metric(

        "Fatalities / Crash",

        f"{avg_fatalities:.2f}"

    )


st.markdown("---")


# =====================================================
# STATE-WISE ANALYSIS
# =====================================================

st.markdown(

    '<div class="section-title">'
    '📍 State-Wise Fatal Crash Analysis'
    '</div>',

    unsafe_allow_html=True

)


col1, col2 = st.columns(2)


with col1:

    fig = create_state_chart(filtered_df)

    if fig is not None:

        st.plotly_chart(
            fig,
            use_container_width=True
        )


with col2:

    if "STATE_NAME" in filtered_df.columns:

        state_data = (

            filtered_df["STATE_NAME"]
            .value_counts()
            .reset_index()

        )

        state_data.columns = [
            "State",
            "Crashes"
        ]

        fig = px.pie(

            state_data,

            names="State",

            values="Crashes",

            hole=0.45,

            title="State-Wise Crash Share"

        )

        fig.update_layout(
            template="plotly_dark"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


st.markdown("---")


# =====================================================
# TEMPORAL ANALYSIS
# =====================================================

st.markdown(

    '<div class="section-title">'
    '📅 Temporal Crash Analysis'
    '</div>',

    unsafe_allow_html=True

)


col1, col2 = st.columns(2)


with col1:

    fig = create_monthly_chart(
        filtered_df
    )

    if fig is not None:

        fig.update_layout(
            template="plotly_dark"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


with col2:

    if "DAY_WEEK" in filtered_df.columns:

        day_data = (

            filtered_df["DAY_WEEK"]
            .value_counts()
            .sort_index()
            .reset_index()

        )

        day_data.columns = [
            "Day",
            "Crashes"
        ]

        fig = px.bar(

            day_data,

            x="Day",

            y="Crashes",

            title="Fatal Crashes by Day of Week",

            color="Crashes"

        )

        fig.update_layout(
            template="plotly_dark"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


st.markdown("---")


# =====================================================
# WEATHER ANALYSIS
# =====================================================

st.markdown(

    '<div class="section-title">'
    '🌦️ Environmental Condition Analysis'
    '</div>',

    unsafe_allow_html=True

)


col1, col2 = st.columns(2)


with col1:

    fig = create_weather_chart(
        filtered_df
    )

    if fig is not None:

        fig.update_layout(
            template="plotly_dark"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


with col2:

    if "LGT_COND" in filtered_df.columns:

        lighting_data = (

            filtered_df["LGT_COND"]
            .value_counts()
            .reset_index()

        )

        lighting_data.columns = [
            "Lighting Condition",
            "Crashes"
        ]

        fig = px.bar(

            lighting_data,

            x="Lighting Condition",

            y="Crashes",

            title="Lighting Condition Analysis",

            color="Crashes"

        )

        fig.update_layout(
            template="plotly_dark"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


st.markdown("---")


# =====================================================
# TIME PERIOD ANALYSIS
# =====================================================

if "TIME_PERIOD" in filtered_df.columns:

    st.markdown(

        '<div class="section-title">'
        '🕒 Time Period Analysis'
        '</div>',

        unsafe_allow_html=True

    )

    time_data = (

        filtered_df["TIME_PERIOD"]
        .value_counts()
        .reset_index()

    )

    time_data.columns = [
        "Time Period",
        "Crashes"
    ]

    fig = px.bar(

        time_data,

        x="Time Period",

        y="Crashes",

        color="Time Period",

        title="Fatal Crashes by Time Period"

    )

    fig.update_layout(
        template="plotly_dark"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# =====================================================
# GEOGRAPHICAL HOTSPOT ANALYSIS
# =====================================================

st.markdown("---")

st.markdown(

    '<div class="section-title">'
    '🌎 Geographical Accident Hotspots'
    '</div>',

    unsafe_allow_html=True

)


if all(

    col in filtered_df.columns

    for col in [
        "LATITUDE",
        "LONGITUD"
    ]

):

    map_df = filtered_df[
        [
            "LATITUDE",
            "LONGITUD"
        ]
    ].copy()

    map_df["LATITUDE"] = pd.to_numeric(
        map_df["LATITUDE"],
        errors="coerce"
    )

    map_df["LONGITUD"] = pd.to_numeric(
        map_df["LONGITUD"],
        errors="coerce"
    )

    map_df = map_df.dropna()

    map_df = map_df[
        map_df["LATITUDE"].between(-90, 90)
        &
        map_df["LONGITUD"].between(-180, 180)
    ]

    if not map_df.empty:

        map_sample = map_df.sample(
            min(10000, len(map_df)),
            random_state=42
        )

        fig = px.scatter_map(

            map_sample,

            lat="LATITUDE",

            lon="LONGITUD",

            zoom=3,

            height=600,

            title="Fatal Crash Geographical Distribution"

        )

        fig.update_layout(
            map_style="carto-darkmatter",
            template="plotly_dark"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:

        st.warning(
            "No valid geographical coordinates available."
        )


# =====================================================
# DATASET EXPLORER
# =====================================================

st.markdown("---")

st.markdown(

    '<div class="section-title">'
    '📁 Dataset Explorer'
    '</div>',

    unsafe_allow_html=True

)


st.write(
    "Explore the filtered FARS accident records."
)

st.dataframe(

    filtered_df,

    use_container_width=True,

    height=400

)


# =====================================================
# DOWNLOAD DATASET
# =====================================================

csv = filtered_df.to_csv(
    index=False
).encode("utf-8")


st.download_button(

    label="⬇️ Download Filtered Dataset",

    data=csv,

    file_name="USA_Traffic_Mortality_Analysis.csv",

    mime="text/csv"

)


# =====================================================
# FOOTER
# =====================================================

st.markdown("---")

st.markdown(

    """

    <div style="text-align:center;color:#8B949E;">

    <h4>USA Traffic Mortality Analytics</h4>

    Developed using Python, Streamlit, Plotly and Machine Learning.

    Dataset Source: National Highway Traffic Safety Administration (NHTSA).

    <br><br>

    Research Project | FARS 2023

    </div>

    """,

    unsafe_allow_html=True

)