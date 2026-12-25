import streamlit as st
import pandas as pd
import pickle
import plotly.express as px


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Urban Noise Pollution Analytics",
    page_icon="🔊",
    layout="wide"
)


# =========================================================
# LOAD DATASETS
# =========================================================

urban = pd.read_csv("DATASETS/urban_noise_clean.csv")
festival = pd.read_csv("DATASETS/festival_noise_clean.csv")


# =========================================================
# LOAD MODEL AND PREPROCESSOR
# =========================================================

with open("linear_regression_model.pkl", "rb") as file:
    model = pickle.load(file)

with open("preprocessor.pkl", "rb") as file:
    preprocessor = pickle.load(file)


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

st.sidebar.title("🔊 Project Menu")

page = st.sidebar.radio(
    "Select Section",
    [
        "🏠 Overview",
        "📈 Urban Analysis",
        "🎉 Festival Analysis",
        "🤖 ML Performance",
        "🔮 Noise Prediction"
    ]
)


# =========================================================
# PROJECT INFORMATION
# =========================================================

st.sidebar.divider()

st.sidebar.subheader("📌 Project Information")

st.sidebar.write(
    "**Title:** AI-Powered Urban Noise Pollution "
    "Analytics & Prediction Using Machine Learning"
)

st.sidebar.write(
    "**Dataset:** Urban Noise + Festival Noise"
)

st.sidebar.write(
    "**ML Models:** Linear Regression, Decision Tree, "
    "Random Forest, Gradient Boosting"
)

st.sidebar.write(
    "**Metrics:** MAE, RMSE, R²"
)

st.sidebar.write(
    "**Technology:** Python, Pandas, Scikit-learn, "
    "Plotly, Streamlit"
)


# =========================================================
# PAGE 1 - OVERVIEW
# =========================================================

if page == "🏠 Overview":

    st.title(
        "🔊 AI-Powered Urban Noise Pollution Analytics & Prediction"
    )

    st.write(
        "This application analyzes urban noise pollution "
        "and predicts noise levels using Machine Learning."
    )

    st.header("📊 Urban Noise Dataset")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Records",
        urban.shape[0]
    )

    col2.metric(
        "Attributes",
        urban.shape[1]
    )

    col3.metric(
        "Average Noise",
        f"{urban['Noise_dB'].mean():.2f} dB"
    )

    col4.metric(
        "Maximum Noise",
        f"{urban['Noise_dB'].max():.2f} dB"
    )

    st.subheader("📋 Dataset Preview")

    st.dataframe(
        urban.head(10),
        use_container_width=True
    )

    st.divider()

    st.header("🎉 Festival Dataset")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Records",
        festival.shape[0]
    )

    col2.metric(
        "Attributes",
        festival.shape[1]
    )

    col3.metric(
        "Average Noise",
        f"{festival['Noise_dB'].mean():.2f} dB"
    )

    col4.metric(
        "Maximum Noise",
        f"{festival['Noise_dB'].max():.2f} dB"
    )

    st.subheader("📋 Festival Dataset Preview")

    st.dataframe(
        festival.head(10),
        use_container_width=True
    )


# =========================================================
# PAGE 2 - URBAN ANALYSIS
# =========================================================

elif page == "📈 Urban Analysis":

    st.title("📈 Urban Noise Analysis")

    # -----------------------------------------------------
    # 1. City
    # -----------------------------------------------------

    st.subheader("🏙️ Average Noise Level by City")

    city_noise = (
        urban.groupby("City")["Noise_dB"]
        .mean()
        .sort_values(ascending=False)
    )

    st.bar_chart(city_noise)

    # -----------------------------------------------------
    # 2. Zone Type
    # -----------------------------------------------------

    st.subheader("🏢 Average Noise Level by Zone Type")

    zone_noise = (
        urban.groupby("Zone_Type")["Noise_dB"]
        .mean()
        .sort_values(ascending=False)
    )

    st.bar_chart(zone_noise)

    # -----------------------------------------------------
    # 3. Festival
    # -----------------------------------------------------

    st.subheader("🎉 Average Noise Level by Festival")

    festival_noise_urban = (
        urban.groupby("Festival")["Noise_dB"]
        .mean()
        .sort_values(ascending=False)
    )

    st.bar_chart(festival_noise_urban)

    # -----------------------------------------------------
    # 4. Time Period
    # -----------------------------------------------------

    st.subheader("⏰ Average Noise Level by Time Period")

    time_noise = (
        urban.groupby("Time_Period")["Noise_dB"]
        .mean()
        .sort_values(ascending=False)
    )

    st.bar_chart(time_noise)

    # -----------------------------------------------------
    # 5. Traffic Volume
    # -----------------------------------------------------

    st.subheader("🚗 Traffic Volume vs Noise Level")

    st.scatter_chart(
        urban,
        x="Traffic_Volume",
        y="Noise_dB"
    )

    # -----------------------------------------------------
    # 6. Vehicle Count
    # -----------------------------------------------------

    st.subheader("🚙 Vehicle Count vs Noise Level")

    st.scatter_chart(
        urban,
        x="Vehicle_Count",
        y="Noise_dB"
    )

    # -----------------------------------------------------
    # 7. Construction Activity
    # -----------------------------------------------------

    st.subheader("🏗️ Construction Activity vs Noise Level")

    st.scatter_chart(
        urban,
        x="Construction_Activity_Percent",
        y="Noise_dB"
    )

    # -----------------------------------------------------
    # 8. Weather Condition
    # -----------------------------------------------------

    st.subheader("🌦️ Noise Level by Weather Condition")

    fig_weather = px.box(
        urban,
        x="Weather_Condition",
        y="Noise_dB",
        title="Noise Level Distribution by Weather Condition"
    )

    st.plotly_chart(
        fig_weather,
        use_container_width=True
    )

    # -----------------------------------------------------
    # 9. Correlation Heatmap
    # -----------------------------------------------------

    st.subheader("🔥 Correlation Heatmap")

    numeric_data = urban.select_dtypes(
        include="number"
    )

    correlation = numeric_data.corr()

    fig_correlation = px.imshow(
        correlation,
        text_auto=True,
        aspect="auto",
        title="Correlation Between Numerical Variables"
    )

    st.plotly_chart(
        fig_correlation,
        use_container_width=True
    )


# =========================================================
# PAGE 3 - FESTIVAL ANALYSIS
# =========================================================

elif page == "🎉 Festival Analysis":

    st.title("🎉 Festival Noise Analysis")

    st.write(
        "This section analyzes festival-related noise levels "
        "using the festival noise dataset."
    )

    # -----------------------------------------------------
    # Festival Dataset Overview
    # -----------------------------------------------------

    st.subheader("📊 Festival Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Records",
        festival.shape[0]
    )

    col2.metric(
        "Attributes",
        festival.shape[1]
    )

    col3.metric(
        "Average Noise",
        f"{festival['Noise_dB'].mean():.2f} dB"
    )

    col4.metric(
        "Maximum Noise",
        f"{festival['Noise_dB'].max():.2f} dB"
    )

    # -----------------------------------------------------
    # 1. Festival
    # -----------------------------------------------------

    st.subheader("🎊 Average Noise Level by Festival")

    festival_noise = (
        festival.groupby("Festival")["Noise_dB"]
        .mean()
        .sort_values(ascending=False)
    )

    st.bar_chart(festival_noise)

    # -----------------------------------------------------
    # 2. City
    # -----------------------------------------------------

    st.subheader("🏙️ Average Festival Noise Level by City")

    festival_city_noise = (
        festival.groupby("City")["Noise_dB"]
        .mean()
        .sort_values(ascending=False)
    )

    st.bar_chart(festival_city_noise)

    # -----------------------------------------------------
    # 3. Event Type
    # -----------------------------------------------------

    st.subheader("🎪 Average Noise Level by Event Type")

    event_noise = (
        festival.groupby("Event_Type")["Noise_dB"]
        .mean()
        .sort_values(ascending=False)
    )

    st.bar_chart(event_noise)

    # -----------------------------------------------------
    # 4. Fireworks
    # -----------------------------------------------------

    st.subheader("🎆 Fireworks vs Noise Level")

    fig_fireworks = px.box(
        festival,
        x="Fireworks",
        y="Noise_dB",
        title="Noise Level Distribution by Fireworks"
    )

    st.plotly_chart(
        fig_fireworks,
        use_container_width=True
    )

    # -----------------------------------------------------
    # 5. Loudspeaker
    # -----------------------------------------------------

    st.subheader("🔊 Loudspeaker Use vs Noise Level")

    fig_loudspeaker = px.box(
        festival,
        x="Loudspeaker_Use",
        y="Noise_dB",
        title="Noise Level Distribution by Loudspeaker Use"
    )

    st.plotly_chart(
        fig_loudspeaker,
        use_container_width=True
    )

    # -----------------------------------------------------
    # 6. People Count
    # -----------------------------------------------------

    st.subheader("👥 People Count vs Noise Level")

    st.scatter_chart(
        festival,
        x="People_Count",
        y="Noise_dB"
    )

    # -----------------------------------------------------
    # 7. Traffic Volume
    # -----------------------------------------------------

    st.subheader("🚗 Festival Traffic Volume vs Noise Level")

    st.scatter_chart(
        festival,
        x="Traffic_Volume",
        y="Noise_dB"
    )

    # -----------------------------------------------------
    # 8. Vehicle Count
    # -----------------------------------------------------

    st.subheader("🚙 Festival Vehicle Count vs Noise Level")

    st.scatter_chart(
        festival,
        x="Vehicle_Count",
        y="Noise_dB"
    )


# =========================================================
# PAGE 4 - MACHINE LEARNING PERFORMANCE
# =========================================================

elif page == "🤖 ML Performance":

    st.title("🤖 Machine Learning Model Performance")

    st.write(
        "Four regression models were trained and evaluated "
        "using MAE, RMSE, and R² metrics."
    )

    # -----------------------------------------------------
    # Model Results
    # -----------------------------------------------------

    model_results = pd.DataFrame({

        "Model": [
            "Linear Regression",
            "Decision Tree",
            "Random Forest",
            "Gradient Boosting"
        ],

        "MAE": [
            3.1896,
            4.8101,
            3.3650,
            3.3027
        ],

        "RMSE": [
            4.0305,
            6.0565,
            4.2591,
            4.1340
        ],

        "R²": [
            0.9314,
            0.8452,
            0.9234,
            0.9279
        ]
    })

    # -----------------------------------------------------
    # Performance Table
    # -----------------------------------------------------

    st.subheader("📊 Model Performance Comparison")

    st.dataframe(
        model_results,
        use_container_width=True,
        hide_index=True
    )

    # -----------------------------------------------------
    # R² Comparison
    # -----------------------------------------------------

    st.subheader("📈 R² Score Comparison")

    r2_chart = (
        model_results
        .set_index("Model")["R²"]
    )

    st.bar_chart(r2_chart)

    # -----------------------------------------------------
    # MAE Comparison
    # -----------------------------------------------------

    st.subheader("📉 MAE Comparison")

    mae_chart = (
        model_results
        .set_index("Model")["MAE"]
    )

    st.bar_chart(mae_chart)

    # -----------------------------------------------------
    # RMSE Comparison
    # -----------------------------------------------------

    st.subheader("📉 RMSE Comparison")

    rmse_chart = (
        model_results
        .set_index("Model")["RMSE"]
    )

    st.bar_chart(rmse_chart)

    # -----------------------------------------------------
    # Selected Model
    # -----------------------------------------------------

    st.subheader("🏆 Selected Model")

    st.success(
        "Linear Regression was selected based on the "
        "evaluation results, with MAE = 3.1896, "
        "RMSE = 4.0305, and R² = 0.9314."
    )


# =========================================================
# PAGE 5 - NOISE PREDICTION
# =========================================================

elif page == "🔮 Noise Prediction":

    st.title("🔮 Noise Level Prediction")

    st.write(
        "Enter the environmental, traffic, and urban "
        "parameters to predict the noise level."
    )

    # =====================================================
    # TIME INFORMATION
    # =====================================================

    st.subheader("📅 Time Information")

    col1, col2, col3 = st.columns(3)

    with col1:

        year = st.number_input(
            "Year",
            min_value=2000,
            max_value=2030,
            value=2026
        )

    with col2:

        month = st.number_input(
            "Month",
            min_value=1,
            max_value=12,
            value=1
        )

    with col3:

        hour = st.number_input(
            "Hour",
            min_value=0,
            max_value=23,
            value=12
        )

    # =====================================================
    # LOCATION AND EVENT INFORMATION
    # =====================================================

    st.subheader("📍 Location and Event Information")

    col1, col2, col3 = st.columns(3)

    with col1:

        day_of_week = st.selectbox(
            "Day of Week",
            urban["Day_of_Week"].unique()
        )

    with col2:

        time_period = st.selectbox(
            "Time Period",
            urban["Time_Period"].unique()
        )

    with col3:

        state = st.selectbox(
            "State",
            urban["State"].unique()
        )

    col1, col2, col3 = st.columns(3)

    with col1:

        city = st.selectbox(
            "City",
            urban["City"].unique()
        )

    with col2:

        zone_type = st.selectbox(
            "Zone Type",
            urban["Zone_Type"].unique()
        )

    with col3:

        event_type = st.selectbox(
            "Event Type",
            urban["Event_Type"].unique()
        )

    # =====================================================
    # FESTIVAL AND TRAFFIC INFORMATION
    # =====================================================

    st.subheader("🎉 Festival and Traffic Information")

    col1, col2, col3 = st.columns(3)

    with col1:

        festival_name = st.selectbox(
            "Festival",
            urban["Festival"].unique()
        )

    with col2:

        holiday = st.selectbox(
            "Holiday",
            urban["Holiday"].unique()
        )

    with col3:

        traffic_volume = st.number_input(
            "Traffic Volume",
            min_value=0.0,
            value=float(
                urban["Traffic_Volume"].median()
            )
        )

    col1, col2, col3 = st.columns(3)

    with col1:

        vehicle_count = st.number_input(
            "Vehicle Count",
            min_value=0.0,
            value=float(
                urban["Vehicle_Count"].median()
            )
        )

    with col2:

        temperature = st.number_input(
            "Temperature (°C)",
            value=float(
                urban["Temperature_C"].median()
            )
        )

    with col3:

        humidity = st.number_input(
            "Humidity (%)",
            min_value=0.0,
            max_value=100.0,
            value=float(
                urban["Humidity_Percent"].median()
            )
        )

    # =====================================================
    # ENVIRONMENTAL INFORMATION
    # =====================================================

    st.subheader("🌦️ Environmental Information")

    col1, col2, col3 = st.columns(3)

    with col1:

        wind_speed = st.number_input(
            "Wind Speed (km/h)",
            min_value=0.0,
            value=float(
                urban["Wind_Speed_kmph"].median()
            )
        )

    with col2:

        population_density = st.number_input(
            "Population Density",
            min_value=0.0,
            value=float(
                urban["Population_Density"].median()
            )
        )

    with col3:

        construction_activity = st.number_input(
            "Construction Activity (%)",
            min_value=0.0,
            max_value=100.0,
            value=float(
                urban["Construction_Activity_Percent"].median()
            )
        )

    col1, col2, col3 = st.columns(3)

    with col1:

        green_coverage = st.number_input(
            "Green Coverage (%)",
            min_value=0.0,
            max_value=100.0,
            value=float(
                urban["Green_Coverage_Percent"].median()
            )
        )

    with col2:

        aqi = st.number_input(
            "AQI",
            min_value=0.0,
            value=float(
                urban["AQI"].median()
            )
        )

    with col3:

        noise_complaints = st.number_input(
            "Noise Complaints",
            min_value=0.0,
            value=float(
                urban["Noise_Complaints"].median()
            )
        )

    col1, col2, col3 = st.columns(3)

    with col1:

        rainfall = st.number_input(
            "Rainfall (mm)",
            min_value=0.0,
            value=float(
                urban["Rainfall_mm"].median()
            )
        )

    with col2:

        precipitation_probability = st.number_input(
            "Precipitation Probability (%)",
            min_value=0.0,
            max_value=100.0,
            value=float(
                urban[
                    "Precipitation_Probability_Percent"
                ].median()
            )
        )

    with col3:

        weather_condition = st.selectbox(
            "Weather Condition",
            urban["Weather_Condition"].unique()
        )

    # =====================================================
    # PREDICTION BUTTON
    # =====================================================

    st.divider()

    predict_button = st.button(
        "🔮 Predict Noise Level",
        type="primary"
    )

    # =====================================================
    # PREDICTION
    # =====================================================

    if predict_button:

        input_data = pd.DataFrame({

            "Year": [year],

            "Month": [month],

            "Day_of_Week": [day_of_week],

            "Hour": [hour],

            "Time_Period": [time_period],

            "State": [state],

            "City": [city],

            "Zone_Type": [zone_type],

            "Event_Type": [event_type],

            "Festival": [festival_name],

            "Holiday": [holiday],

            "Traffic_Volume": [traffic_volume],

            "Vehicle_Count": [vehicle_count],

            "Temperature_C": [temperature],

            "Humidity_Percent": [humidity],

            "Wind_Speed_kmph": [wind_speed],

            "Population_Density": [
                population_density
            ],

            "Construction_Activity_Percent": [
                construction_activity
            ],

            "Green_Coverage_Percent": [
                green_coverage
            ],

            "AQI": [aqi],

            "Noise_Complaints": [
                noise_complaints
            ],

            "Rainfall_mm": [rainfall],

            "Precipitation_Probability_Percent": [
                precipitation_probability
            ],

            "Weather_Condition": [
                weather_condition
            ]
        })

        # -------------------------------------------------
        # PREPROCESSING
        # -------------------------------------------------

        input_encoded = preprocessor.transform(
            input_data
        )

        # -------------------------------------------------
        # PREDICTION
        # -------------------------------------------------

        prediction = model.predict(
            input_encoded
        )

        predicted_noise = prediction[0]

        # -------------------------------------------------
        # DISPLAY RESULT
        # -------------------------------------------------

        st.success(
            "Prediction completed successfully!"
        )

        st.metric(
            "🔊 Predicted Noise Level",
            f"{predicted_noise:.2f} dB"
        )

        # =================================================
        # NOISE CATEGORY
        # =================================================

        if predicted_noise < 55:

            noise_category = "Low Noise"

            message = (
                "The predicted noise level is relatively low."
            )

        elif predicted_noise < 70:

            noise_category = "Moderate Noise"

            message = (
                "The predicted noise level is moderate."
            )

        elif predicted_noise < 85:

            noise_category = "High Noise"

            message = (
                "The predicted noise level is relatively high."
            )

        else:

            noise_category = "Very High Noise"

            message = (
                "The predicted noise level is very high."
            )

        # =================================================
        # INTERPRETATION
        # =================================================

        st.subheader(
            "📌 Noise Level Interpretation"
        )

        st.info(
            f"**Noise Category:** {noise_category}\n\n"
            f"{message}"
        )