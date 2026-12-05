# Petrol price prediction using RNN and LSTM
# The models are trained in petrol_rnn_lstm_simple.ipynb.
# This app only reads the saved results and shows them.

import json
import os

import pandas as pd
import streamlit as st

# paths are relative to this file, so it also works after deployment
folder = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(folder, "dataset", "train_data.csv")
results_path = os.path.join(folder, "results")

st.title("Petrol Price Prediction")
st.write("I trained a SimpleRNN and an LSTM on weekly petrol prices (USD). "
         "Both use the last 52 weeks to predict the next week.")

# stop here if the notebook results are missing
if not os.path.exists(os.path.join(results_path, "metrics.json")):
    st.error("Results not found. Please run the notebook first.")
    st.stop()

# load the training data
train = pd.read_csv(data_path)
train["Date"] = pd.to_datetime(train["Date"], format="%m/%d/%Y")
train = train.sort_values("Date")
train["Petrol (USD)"] = train["Petrol (USD)"].interpolate()  # fill missing weeks

# load the saved results
forecast = pd.read_csv(os.path.join(results_path, "weekly_forecast.csv"))
forecast["Date"] = pd.to_datetime(forecast["Date"])

validation = pd.read_csv(os.path.join(results_path, "validation_predictions.csv"))
validation["Date"] = pd.to_datetime(validation["Date"])

with open(os.path.join(results_path, "metrics.json")) as f:
    metrics = json.load(f)

# ---------- user input ----------
st.header("Choose your options")

choice = st.radio("Which model do you want to use?",
                  ["RNN", "LSTM", "Compare both"], horizontal=True)

weeks = st.slider("How many weeks ahead?", 1, len(forecast), min(12, len(forecast)))

selected = forecast.head(weeks)
target_date = selected["Date"].iloc[-1].strftime("%d %b %Y")
last_price = train["Petrol (USD)"].iloc[-1]

# last 2 years of real prices, to show before the forecast
history = train.tail(104).set_index("Date")[["Petrol (USD)"]]
history = history.rename(columns={"Petrol (USD)": "Actual price"})


# shows the prediction and chart for one model
def show_model(name):
    price = selected[name].iloc[-1]
    st.subheader(name)
    st.metric("Predicted price on " + target_date,
              f"${price:.2f}",
              f"{price - last_price:+.2f} from last known price",
              delta_color="off")
    chart_data = pd.concat([history, selected.set_index("Date")[[name]]])
    st.line_chart(chart_data)


# ---------- prediction ----------
st.header("Prediction")

if choice == "Compare both":
    left, right = st.columns(2)
    with left:
        show_model("RNN")
    with right:
        show_model("LSTM")

    st.subheader("Both forecasts together")
    st.line_chart(selected.set_index("Date")[["RNN", "LSTM"]])

    table = selected[["Date", "RNN", "LSTM"]].copy()
    table["Difference"] = table["RNN"] - table["LSTM"]
    table["Date"] = table["Date"].dt.date
    st.dataframe(table.round(2), hide_index=True)
else:
    show_model(choice)
    table = selected[["Date", choice]].copy()
    table["Date"] = table["Date"].dt.date
    st.dataframe(table.round(2), hide_index=True)

# ---------- how good are the models ----------
st.header("How accurate are the models?")

if choice == "Compare both":
    models = ["RNN", "LSTM"]
else:
    models = [choice]

st.write("One week ahead results on the validation data (last 2 years):")
scores = pd.DataFrame(metrics["one_week_ahead"]).T
st.dataframe(scores.loc[scores.index.isin(models + ["Naive"])].round(3))
st.caption("Naive just repeats this week's price for next week. "
           "A useful model should try to beat it.")

st.line_chart(validation.set_index("Date")[["Actual"] + models])

st.write(f"Average error (MAE) when predicting {metrics['weeks_ahead']} weeks ahead:")
columns = st.columns(len(models))
for column, name in zip(columns, models):
    column.metric(name, f"${metrics['multi_step_mae'][name]:.2f}")

if choice == "Compare both":
    st.success(f"{metrics['better_model']} did better on the multi-week test.")

st.info("Note: each predicted week is used as input for the next one, "
        "so errors add up and far-off predictions are less reliable.")

# ---------- raw data ----------
if st.checkbox("Show training data"):
    st.line_chart(train.set_index("Date")["Petrol (USD)"])
    st.dataframe(train.tail(20), hide_index=True)

# ---------- download ----------
test_file = os.path.join(results_path, "test_data_predictions_nn.csv")
if os.path.exists(test_file):
    with open(test_file, "rb") as f:
        st.download_button("Download test predictions", f.read(),
                           "test_data_predictions_nn.csv", "text/csv")
