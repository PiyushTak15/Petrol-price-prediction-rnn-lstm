# Petrol Price Forecasting with RNN and LSTM

Predicting weekly petrol prices (USD) with two recurrent neural networks, a **SimpleRNN** and an **LSTM**, built in Keras. The results are shown in a Streamlit app.

**Live app:** https://petrol-price-prediction-rnn-lstm-9rfkghnzbnkmbhrgxuwkal.streamlit.app/

## What it does

- Uses the last 52 weeks of prices to predict the next week.
- Trains the RNN and the LSTM with the same size, so the comparison is fair.
- Compares both with a simple "same as last week" baseline, one week ahead and over longer horizons.
- Predicts the dates in `test_data.csv` and saves them to a CSV.
- Shows everything in a Streamlit app with four tabs: Data, Model comparison, Forecast, About.

## Project structure

```
petrol-price-forecasting/
├── app.py                          Streamlit app
├── petrol_rnn_lstm_simple.ipynb    notebook: data, models, training, results
├── requirements.txt                packages for the Streamlit app (kept small on purpose)
├── requirements-notebook.txt       packages for running the notebook (TensorFlow etc.)
├── dataset/
│   ├── train_data.csv              weekly prices (Date, Petrol (USD))
│   └── test_data.csv               dates to predict (Date, Prediction)
├── results/                        saved by the notebook, read by the app
└── models/                         trained models saved by the notebook
```

## Results

Run the notebook and fill this in with your own numbers (they are also in `results/metrics.json`).

| Model | One week ahead MAE (USD) | Multi-step MAE (USD) |
|---|---|---|
| Naive (last value) | | |
| RNN | | |
| LSTM | | |

## Run it yourself

Use a Python version that your TensorFlow install supports.

**1. Train the models (notebook)**

```bash
pip install -r requirements-notebook.txt
jupyter notebook petrol_rnn_lstm_simple.ipynb
```

Run all the cells from the main project folder. The last cell of the notebook saves the models to `models/` and the results to `results/`. On Google Colab, upload the `data` folder next to the notebook first.

**2. Open the app**

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app does not train anything. It only reads `data/` and `results/`, so it needs the notebook to be run first.

## Deploy

1. Create a new repository on GitHub and upload all the files (keep the folder structure). Make sure the `results/` folder with the files saved by the notebook is included.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app**, choose the repository and branch, and set the main file path to `app.py`.
4. Click **Deploy**.

Streamlit Cloud installs the packages from `requirements.txt`. TensorFlow is left out of that file on purpose, so the app builds quickly.

## Notes

- Petrol prices behave a lot like a random walk, so predictions far ahead are uncertain.
- The test file dates (1/1/2019 ... 1/12/2019, 1/1/2020 ... 1/4/2020) are read as the first day of each month (day/month/year). If they mean something else, change the `"%d/%m/%Y"` format in the notebook cell that converts `test["Date"]`.
- Results change slightly every run because of random starting weights.

## Author

Your Name · Piyush Tak
