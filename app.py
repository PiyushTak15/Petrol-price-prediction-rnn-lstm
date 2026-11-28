"""Streamlit app: petrol price forecasting with an RNN and an LSTM.

The app does not train anything. It reads the training data from data/ and the
results saved by petrol_rnn_lstm_simple.ipynb from results/.
"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "dataset"
RESULTS_DIR = BASE_DIR / "results"
PRICE_COL = "Petrol (USD)"

st.set_page_config(page_title="Petrol Price Forecasting", page_icon="⛽", layout="wide")


@st.cache_data
def load_train():
    df = pd.read_csv(DATA_DIR / "train_data.csv")
    df["Date"] = pd.to_datetime(df["Date"], format="%m/%d/%Y")
    df = df.sort_values("Date").reset_index(drop=True)
    df[PRICE_COL] = df[PRICE_COL].interpolate()      # 2 missing weeks
    return df


@st.cache_data
def load_results():
    """Returns a dict with all the saved results, or None if the notebook has not been run yet."""
    csv_files = {
        "test_predictions": "test_data_predictions_nn.csv",
        "weekly": "weekly_forecast.csv",
        "validation": "validation_predictions.csv",
        "loss": "loss_history.csv",
    }
    results = {}
    for key, name in csv_files.items():
        path = RESULTS_DIR / name
        if not path.exists():
            return None
        results[key] = pd.read_csv(path)

    metrics_path = RESULTS_DIR / "metrics.json"
    if not metrics_path.exists():
        return None
    results["metrics"] = json.loads(metrics_path.read_text())

    results["weekly"]["Date"] = pd.to_datetime(results["weekly"]["Date"])
    results["validation"]["Date"] = pd.to_datetime(results["validation"]["Date"])
    return results


def show_missing_results():
    st.info(
        "The model results are not in this repository yet. "
        "Run `petrol_rnn_lstm_simple.ipynb` from top to bottom. It saves everything this page needs "
        "into the `results/` folder. Then commit that folder to GitHub and this page will fill in."
    )


train = load_train()
results = load_results()

st.title("Petrol Price Forecasting with RNN and LSTM")
st.caption(
    "Weekly petrol prices in USD. A SimpleRNN and an LSTM look at the last 52 weeks "
    "and predict the next week. Longer forecasts feed each prediction back in as the next input."
)

tab_data, tab_compare, tab_forecast, tab_about = st.tabs(
    ["Data", "Model comparison", "Forecast", "About"]
)

# ---------------------------------------------------------------- Data
with tab_data:
    st.subheader("Training data")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Weeks of data", f"{len(train):,}")
    c2.metric("From", train["Date"].min().strftime("%d %b %Y"))
    c3.metric("To", train["Date"].max().strftime("%d %b %Y"))
    c4.metric("Latest price (USD)", f"{train[PRICE_COL].iloc[-1]:.2f}")

    years = st.slider("Years of history to show", min_value=1, max_value=16, value=16)
    cutoff = train["Date"].max() - pd.DateOffset(years=years)
    shown = train[train["Date"] >= cutoff]
    st.line_chart(shown.set_index("Date")[PRICE_COL])

    with st.expander("Summary numbers and the latest rows"):
        st.dataframe(train[PRICE_COL].describe().round(2).to_frame(PRICE_COL))
        st.dataframe(train.tail(20), hide_index=True)

# ---------------------------------------------------------------- Model comparison
with tab_compare:
    if results is None:
        show_missing_results()
    else:
        metrics = results["metrics"]

        st.subheader("One week ahead (validation data: last 2 years)")
        one_week = pd.DataFrame(metrics["one_week_ahead"]).T.round(3)
        st.dataframe(one_week)
        st.caption(
            "Naive means 'next week is the same as this week'. "
            "A price series that changes slowly makes this a hard baseline to beat."
        )

        st.subheader(f"Predicting {metrics['weeks_ahead']} weeks ahead")
        multi = pd.Series(metrics["multi_step_mae"], name="Average MAE (USD)").round(2).to_frame()
        st.dataframe(multi)
        st.write(f"Better network on this test: **{metrics['better_model']}**")

        st.subheader("Validation data: actual vs predicted (one week ahead)")
        validation = results["validation"].set_index("Date")
        st.line_chart(validation[["Actual", "Naive", "RNN", "LSTM"]])

        st.subheader("Training loss")
        loss = results["loss"]
        left, right = st.columns(2)
        for column, name in [(left, "RNN"), (right, "LSTM")]:
            part = loss[loss["model"] == name].set_index("epoch")[["loss", "val_loss"]]
            column.markdown(f"**{name}**")
            column.line_chart(part)

# ---------------------------------------------------------------- Forecast
with tab_forecast:
    if results is None:
        show_missing_results()
    else:
        weekly = results["weekly"]
        max_weeks = len(weekly)

        c1, c2, c3 = st.columns(3)
        model_choice = c1.selectbox("Model", ["RNN", "LSTM", "Both"], index=2)
        weeks = c2.slider("Weeks ahead to show", min_value=1, max_value=max_weeks, value=max_weeks)
        history_years = c3.slider("Years of past data to show", min_value=1, max_value=10, value=3)

        model_cols = ["RNN", "LSTM"] if model_choice == "Both" else [model_choice]

        last_date = train["Date"].iloc[-1]
        last_price = train[PRICE_COL].iloc[-1]
        cutoff = last_date - pd.DateOffset(years=history_years)

        history = (
            train[train["Date"] >= cutoff]
            .set_index("Date")[[PRICE_COL]]
            .rename(columns={PRICE_COL: "History"})
        )
        forecast = weekly.head(weeks).set_index("Date")[model_cols]
        # start the forecast line at the last real price so the lines connect
        start = pd.DataFrame({c: [last_price] for c in model_cols}, index=[last_date])
        forecast = pd.concat([start, forecast])

        st.line_chart(pd.concat([history, forecast], axis=1))

        st.subheader("Predictions for the test dates")
        test_pred = results["test_predictions"]
        table = test_pred[["Forecast_Date", "Weeks_Ahead", "Prediction_RNN", "Prediction_LSTM", "Prediction"]]
        st.dataframe(table, hide_index=True)
        st.caption("The Prediction column uses the better network from the Model comparison tab.")

        st.download_button(
            "Download predictions (CSV)",
            data=test_pred.to_csv(index=False),
            file_name="test_data_predictions_nn.csv",
            mime="text/csv",
        )

# ---------------------------------------------------------------- About
with tab_about:
    st.subheader("How it works")
    st.markdown(
        """
1. The weekly prices are scaled between 0 and 1.
2. Every sample is the last 52 weeks, and the target is the next week.
3. A SimpleRNN and an LSTM (64 units each, same layers otherwise) are trained on these samples.
   The last 2 years are kept as validation data and early stopping picks the best epoch.
4. Both networks are trained again on all the data. To predict further ahead, each predicted
   week is added to the history and used as the next input.
5. Every test date takes the prediction for its week.

**Things to keep in mind**
- Petrol prices are hard to predict far ahead, so the later dates are not very reliable.
- Small errors build up when predictions are used as inputs.
- The test file dates (1/1/2019 ... 1/12/2019, 1/1/2020 ...) are read as the first day of each month.

The notebook `petrol_rnn_lstm_simple.ipynb` has all the code. Re-run it to change the window size,
number of units or epochs, then commit the new `results/` folder.
        """
    )
