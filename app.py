import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st



# Page setup
st.set_page_config(
    page_title="Forex Currency Predictor",
    layout="wide"
)

st.title("Future Forex Currency Price Prediction Model")


# Load saved files
options = joblib.load("models/currency_options.pkl")
best_models_df = pd.read_csv("outputs/best_models_summary.csv")



# Load and clean data
@st.cache_data
def load_data():
    data = pd.read_csv("data/Foreign_Exchange_Rates.xls")

    data = data.drop(columns=["Unnamed: 0", "Unnamed: 24"], errors="ignore")

    data["Time Serie"] = pd.to_datetime(data["Time Serie"], format="%d-%m-%Y")

    data = data.sort_values("Time Serie")

    data = data.replace("ND", np.nan)

    for col in data.columns:
        if col != "Time Serie":
            data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.ffill().bfill()

    return data


data = load_data()



# Forecast function
def make_forecast(selected_currency, forecast_days):
    """
    Loads the correct saved model and forecasts using the correct method.
    Handles ARIMA, Prophet and XGBoost.
    """

    currency_col = options[selected_currency]

    safe_name = selected_currency.replace(" ", "_").replace("$", "")

    model_path = f"models/{safe_name}_best_model.pkl"

    model = joblib.load(model_path)

    model_type = best_models_df.loc[
        best_models_df["Currency"] == selected_currency,
        "Best Model"
    ].values[0]

    last_date = data["Time Serie"].max()

    future_dates = pd.bdate_range(
        start=last_date + pd.Timedelta(days=1),
        periods=int(forecast_days)
    )


    # ARIMA prediction
    if model_type == "ARIMA":
        predictions = model.forecast(steps=int(forecast_days))


    # Prophet prediction
    elif model_type == "Prophet":
        future = pd.DataFrame({"ds": future_dates})
        forecast = model.predict(future)
        predictions = forecast["yhat"].values


    # XGBoost prediction
    elif model_type == "XGBoost":
        recent_values = list(data[currency_col].tail(7).values)
        predictions = []

        for date in future_dates:
            features = {
                "lag_1": recent_values[-1],
                "lag_2": recent_values[-2],
                "lag_3": recent_values[-3],
                "lag_4": recent_values[-4],
                "lag_5": recent_values[-5],
                "lag_6": recent_values[-6],
                "lag_7": recent_values[-7],
                "day": date.day,
                "month": date.month,
                "year": date.year,
                "dayofweek": date.dayofweek
            }

            X_future = pd.DataFrame([features])

            pred = model.predict(X_future)[0]

            predictions.append(pred)
            recent_values.append(pred)

    else:
        st.error(f"Unknown model type: {model_type}")
        return None, None

    forecast_df = pd.DataFrame({
        "Date": future_dates,
        "Forecast": predictions
    })

    return forecast_df, model_type



# Streamlit form
with st.form(key="user_form"):

    selected_currency = st.selectbox(
        "Choose a currency:",
        list(options.keys())
    )

    forecast_days = st.number_input(
        "Enter number of days to forecast:",
        min_value=1,
        max_value=100,
        value=30,
        step=1
    )

    submit_button = st.form_submit_button(label="Generate Predictions")



# Show results
if submit_button:

    forecast_df, model_type = make_forecast(selected_currency, forecast_days)

    if forecast_df is not None:

        st.subheader(f"Forecast for {selected_currency}")

        st.write(f"Best model used: **{model_type}**")

        st.dataframe(forecast_df)

        st.line_chart(
            forecast_df.set_index("Date")["Forecast"]
        )

        fig, ax = plt.subplots(figsize=(10, 5))
        currency_col = options[selected_currency]

        
        # Plot forecast
        ax.plot(
            forecast_df["Date"],
            forecast_df["Forecast"],
        )

        st.pyplot(fig)