import plotly.express as px


def create_state_chart(df):

    if "STATE_NAME" not in df.columns:

        return None

    data = (
        df["STATE_NAME"]
        .value_counts()
        .head(15)
        .reset_index()
    )

    data.columns = [
        "State",
        "Fatal Crashes"
    ]

    fig = px.bar(
        data,
        x="Fatal Crashes",
        y="State",
        orientation="h",
        color="Fatal Crashes",
        color_continuous_scale="Viridis",
        title="Top 15 States by Fatal Crashes"
    )

    fig.update_layout(
        template="plotly_white",
        height=550
    )

    return fig


def create_monthly_chart(df):

    if "MONTH" not in df.columns:

        return None

    data = (
        df.groupby("MONTH")
        .size()
        .reset_index(name="Crashes")
    )

    fig = px.line(
        data,
        x="MONTH",
        y="Crashes",
        markers=True,
        title="Monthly Fatal Crash Trends"
    )

    fig.update_layout(
        template="plotly_white"
    )

    return fig


def create_weather_chart(df):

    if "WEATHER" not in df.columns:

        return None

    data = (
        df["WEATHER"]
        .value_counts()
        .reset_index()
    )

    data.columns = [
        "Weather",
        "Crashes"
    ]

    fig = px.pie(
        data,
        names="Weather",
        values="Crashes",
        hole=0.45,
        title="Weather Conditions"
    )

    fig.update_layout(
        template="plotly_white"
    )

    return fig