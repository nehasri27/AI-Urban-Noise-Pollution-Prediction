 🔊 AI-Powered Urban Noise Pollution Analytics & Prediction Using Machine Learning

 📌 Project Overview

This project is a Machine Learning-based application designed to analyze urban and festival noise pollution and predict noise levels using environmental, traffic, geographical and event-related factors.

The application provides an interactive Streamlit dashboard for data visualization, model performance comparison and noise level prediction.

 🎯 Objectives

- Analyze urban and festival noise pollution patterns.
- Identify factors associated with noise pollution.
- Compare multiple Machine Learning regression models.
- Predict noise levels based on user-provided parameters.
- Develop an interactive and user-friendly analytics dashboard.

 ✨ Key Features

- Urban Noise Pollution Analysis
- Festival Noise Pollution Analysis
- Exploratory Data Analysis (EDA)
- Interactive Data Visualization
- Machine Learning Model Comparison
- Noise Level Prediction in Decibels (dB)
- Noise Level Categorization

 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming |
| Pandas | Data analysis |
| NumPy | Numerical operations |
| Scikit-learn | Machine Learning |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Plotly | Interactive charts |
| Streamlit | Web application |
| Pickle | Model serialization |

 📊 Dataset Description

The project uses two datasets:

 Urban Noise Dataset

- City and state
- Zone type
- Traffic volume
- Vehicle count
- Weather conditions
- Population density
- Construction activity
- Green coverage
- Air Quality Index
- Noise complaints
- Noise level (dB)

Festival Noise Dataset

- Festival name
- City
- Event type
- Fireworks
- Loudspeaker usage
- People count
- Traffic volume
- Vehicle count
- Noise level (dB)

 🤖 Machine Learning Models

The application compares four regression models:

1. Linear Regression
2. Decision Tree
3. Random Forest
4. Gradient Boosting

 📈 Model Performance

| Model | MAE | RMSE | R² Score |
|---|---:|---:|---:|
| Linear Regression | 3.1896 | 4.0305 | 0.9314 |
| Decision Tree | 4.8101 | 6.0565 | 0.8452 |
| Random Forest | 3.3650 | 4.2591 | 0.9234 |
| Gradient Boosting | 3.3027 | 4.1340 | 0.9279 |

 🏆 Best Performing Model

Linear Regression was selected based on the reported evaluation results.

- R² Score: 0.9314
- MAE: 3.1896
- RMSE: 4.0305

The model explains approximately 93.14% of the variance in noise levels on the reported evaluation data.

 🖥️ Application Modules

### 1. Overview

Displays dataset information, total records, attributes, average noise levels and maximum noise levels.

### 2. Urban Noise Analysis

Analyzes noise pollution based on city, zone type, festivals, traffic, construction activity and weather conditions.

### 3. Festival Noise Analysis

Explores noise levels associated with festivals, fireworks, loudspeakers, crowd size and traffic.

### 4. Machine Learning Performance

Displays model evaluation metrics and performance comparison charts.

### 5. Noise Level Prediction

Accepts user inputs, applies preprocessing and predicts noise levels using the selected Linear Regression model.

## 🔊 Noise Level Categorization

| Predicted Noise Level | Category |
|---|---|
| Below 55 dB | Low Noise |
| 55 to below 70 dB | Moderate Noise |
| 70 to below 85 dB | High Noise |
| 85 dB and above | Very High Noise |

These categories are application-defined interpretations and are not official regulatory exposure limits.

## 📂 Project Structure

- DATASETS/
  - urban_noise_clean.csv
  - festival_noise_clean.csv
- app.py
- check_dataset.py
- festival_eda.py
- linear_regression_model.pkl
- preprocessor.pkl
- requirements.txt
- README.md
- screenshots/

## ⚙️ Installation and Execution

### Step 1: Clone or download the repository

Download the project from GitHub and open the project folder in your terminal.

### Step 2: Install the required libraries

`pip install -r requirements.txt`

### Step 3: Run the Streamlit application

`streamlit run app.py`

### Step 4: Open the application

`http://localhost:8501`

## 📸 Application Screenshots

- Project Overview Dashboard
- Urban Noise Analysis
- Festival Noise Analysis
- Machine Learning Performance
- Noise Level Prediction

## 🌍 Potential Applications

- Smart city development
- Environmental monitoring
- Urban planning
- Traffic management
- Festival and event planning
- Noise pollution awareness

## 🚀 Future Enhancements

- Real-time noise monitoring using IoT sensors.
- Integration with live weather and traffic APIs.
- Geographical noise pollution mapping.
- Automated noise level alerts.
- Advanced Machine Learning and Deep Learning models.
- Cloud deployment.

## 🎓 Skills Demonstrated

- Python Programming
- Data Analysis
- Exploratory Data Analysis
- Data Visualization
- Machine Learning
- Predictive Analytics
- Model Evaluation
- Streamlit Application Development

## 📝 Conclusion

This project demonstrates the application of Machine Learning and Data Analytics to environmental noise pollution. It combines exploratory analysis, predictive modeling and interactive visualization to support a better understanding of urban and festival noise patterns.

⭐ If you find this project useful, consider giving this repository a star!

