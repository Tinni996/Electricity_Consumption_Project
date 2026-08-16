import streamlit as st
import pandas as pd
import joblib
from datetime import datetime

# ============================================================
# PAGE SETTINGS
# ============================================================

st.set_page_config(
    page_title="Electricity Consumption Prediction",
    page_icon="⚡",
    layout="wide"
)

# ============================================================
# LOAD MODEL
# ============================================================

model = joblib.load("best_electricity_model.pkl")

# ============================================================
# NORMALIZATION RANGES
# Dataset contains normalized values from 0 to 1.
# These ranges convert real-world values into that scale.
# ============================================================

TEMP_MIN = 0
TEMP_MAX = 45

HUMIDITY_MIN = 0
HUMIDITY_MAX = 100

WIND_MIN = 0
WIND_MAX = 30

CONSUMPTION_MIN = 0
CONSUMPTION_MAX = 10


def normalize(value, minimum, maximum):
    return (value - minimum) / (maximum - minimum)


# ============================================================
# HEADER
# ============================================================

st.title("⚡ AI-Based Electricity Consumption Prediction System")

st.write(
    "An AI-based decision support system that predicts "
    "household electricity consumption level and provides "
    "energy-saving recommendations."
)

st.divider()

# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("🏠 About the Project")

st.sidebar.write(
    """
This system predicts household electricity consumption as:

• LOW
• MEDIUM
• HIGH

The system uses five Machine Learning algorithms:
"""
)

st.sidebar.write(
    """
1. Logistic Regression
2. Decision Tree
3. Random Forest
4. K-Nearest Neighbors
5. Gradient Boosting
"""
)

st.sidebar.success("🏆 Best Model: Logistic Regression")

st.sidebar.info(
    """
Evaluation Metrics:

• Accuracy\n
• Precision\n
• Recall\n
• F1-Score\n
• Confusion Matrix
"""
)

# ============================================================
# CURRENT DATE AND TIME
# ============================================================

now = datetime.now()

# ============================================================
# INPUT SECTION
# ============================================================

st.header("🏠 Household Information")

st.info(
    "Enter real-world household and environmental information. "
    "The system automatically converts these values into the "
    "format required by the Machine Learning model."
)

# ============================================================
# ENVIRONMENTAL INFORMATION
# ============================================================

st.subheader("🌤 Environmental Information")

col1, col2, col3 = st.columns(3)

with col1:
    temperature_real = st.number_input(
        "🌡️ Temperature (°C)",
        min_value=0.0,
        max_value=45.0,
        value=30.0,
        step=0.5
    )

with col2:
    humidity_real = st.number_input(
        "💧 Humidity (%)",
        min_value=0.0,
        max_value=100.0,
        value=70.0,
        step=1.0
    )

with col3:
    wind_speed_real = st.number_input(
        "💨 Wind Speed (km/h)",
        min_value=0.0,
        max_value=30.0,
        value=10.0,
        step=1.0
    )

# ============================================================
# ELECTRICITY CONSUMPTION
# ============================================================

st.subheader("⚡ Recent Household Electricity Usage")

avg_consumption_real = st.number_input(
    "Average Recent Consumption (kWh)",
    min_value=0.0,
    max_value=10.0,
    value=4.0,
    step=0.1
)

st.caption(
    "Example: A household may consume around 4 kWh during "
    "a recent period depending on appliances and usage."
)

# ============================================================
# DATE AND TIME
# ============================================================

st.subheader("📅 Prediction Time")

col1, col2 = st.columns(2)

with col1:
    prediction_date = st.date_input(
        "Date",
        value=now.date()
    )

with col2:
    prediction_hour = st.slider(
        "Hour of Day",
        min_value=0,
        max_value=23,
        value=now.hour
    )

# ============================================================
# AUTOMATIC DATE FEATURES
# ============================================================

year = prediction_date.year
month = prediction_date.month
day = prediction_date.day

day_of_week = prediction_date.weekday()

is_weekend = 1 if day_of_week >= 5 else 0

day_names = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday"
]

day_name = day_names[day_of_week]

# ============================================================
# CONVERT REAL VALUES TO MODEL SCALE
# ============================================================

temperature = normalize(
    temperature_real,
    TEMP_MIN,
    TEMP_MAX
)

humidity = normalize(
    humidity_real,
    HUMIDITY_MIN,
    HUMIDITY_MAX
)

wind_speed = normalize(
    wind_speed_real,
    WIND_MIN,
    WIND_MAX
)

avg_past_consumption = normalize(
    avg_consumption_real,
    CONSUMPTION_MIN,
    CONSUMPTION_MAX
)

# ============================================================
# HISTORICAL FEATURES
#
# The dataset requires lag features.
# For the user interface, these are estimated from the
# recent average consumption rather than asking the user
# for confusing normalized values.
# ============================================================

consumption_lag_1 = avg_past_consumption
consumption_lag_3 = avg_past_consumption
consumption_lag_6 = avg_past_consumption
consumption_lag_24 = avg_past_consumption

# ============================================================
# PREDICTION BUTTON
# ============================================================

st.divider()

if st.button(
    "⚡ PREDICT ELECTRICITY CONSUMPTION",
    use_container_width=True
):

    # ========================================================
    # CREATE MODEL INPUT
    # ========================================================

    input_data = pd.DataFrame([[
        temperature,
        humidity,
        wind_speed,
        avg_past_consumption,
        year,
        month,
        day,
        prediction_hour,
        day_of_week,
        is_weekend,
        consumption_lag_1,
        consumption_lag_3,
        consumption_lag_6,
        consumption_lag_24
    ]], columns=[
        "Temperature",
        "Humidity",
        "Wind_Speed",
        "Avg_Past_Consumption",
        "Year",
        "Month",
        "Day",
        "Hour",
        "DayOfWeek",
        "Is_Weekend",
        "Consumption_Lag_1",
        "Consumption_Lag_3",
        "Consumption_Lag_6",
        "Consumption_Lag_24"
    ])

    # ========================================================
    # PREDICTION
    # ========================================================

    prediction = model.predict(input_data)

    result = prediction[0]

    # ========================================================
    # RESULT
    # ========================================================

    st.divider()

    st.header("🔮 Prediction Result")

    if result == "Low":

        st.success(
            "🟢 LOW ELECTRICITY CONSUMPTION"
        )

        st.write(
            "The system predicts relatively low electricity "
            "consumption for the given conditions."
        )

        st.info(
            "💡 Recommendation: Continue efficient electricity "
            "usage and avoid unnecessary appliance operation."
        )

    elif result == "Medium":

        st.warning(
            "🟡 MEDIUM ELECTRICITY CONSUMPTION"
        )

        st.write(
            "The system predicts moderate electricity "
            "consumption for the given conditions."
        )

        st.info(
            "💡 Recommendation: Reduce unnecessary appliance "
            "usage and switch off lights, fans and other devices "
            "when they are not required."
        )

    elif result == "High":

        st.error(
            "🔴 HIGH ELECTRICITY CONSUMPTION"
        )

        st.write(
            "The system predicts high electricity consumption "
            "for the given conditions."
        )

        st.info(
            "💡 Recommendation: Check high-power appliances "
            "such as air conditioners, heaters and other "
            "energy-intensive devices."
        )

    # ========================================================
    # INPUT SUMMARY
    # ========================================================

    st.subheader("📋 Prediction Information")

    summary = pd.DataFrame({
        "Parameter": [
            "Temperature",
            "Humidity",
            "Wind Speed",
            "Recent Electricity Consumption",
            "Date",
            "Hour",
            "Day",
            "Weekend"
        ],

        "Value": [
            f"{temperature_real:.1f} °C",
            f"{humidity_real:.0f} %",
            f"{wind_speed_real:.1f} km/h",
            f"{avg_consumption_real:.1f} kWh",
            str(prediction_date),
            f"{prediction_hour}:00",
            day_name,
            "Yes" if is_weekend else "No"
        ]
    })

    st.dataframe(
        summary,
        use_container_width=True,
        hide_index=True
    )

    # ========================================================
    # MODEL INPUT INFORMATION
    # ========================================================

    with st.expander("🔍 View Processed ML Input"):

        st.write(
            "The real-world values above are converted to the "
            "normalized values required by the trained model."
        )

        st.dataframe(
            input_data,
            use_container_width=True,
            hide_index=True
        )
        
# ============================================================
# MODEL EVALUATION
# ============================================================

st.divider()

st.header("📊 Model Performance Evaluation")

try:

    results = pd.read_csv("model_comparison_results.csv")

    st.dataframe(
        results,
        use_container_width=True,
        hide_index=True
    )

except FileNotFoundError:

    st.warning(
        "Model comparison results file was not found."
    )


# ============================================================
# CONFUSION MATRIX
# ============================================================

st.subheader("🔲 Confusion Matrix")

try:

    st.image(
    "confusion_matrix.png",
    caption="Confusion Matrix of the Best Model",
    width=600
    )

except FileNotFoundError:

    st.warning(
        "Confusion matrix image could not be loaded."
    )
    

    
