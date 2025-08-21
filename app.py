import streamlit as st
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from keras.models import Sequential
from keras.layers import LSTM, Dense

st.title("📈 Stock Price Predictor (LSTM)")
st.write("Predict stock prices using an LSTM model")

ticker = st.text_input("Enter stock ticker (e.g., AAPL):", "AAPL")

@st.cache_data
def load_data(ticker):
    df = yf.download(ticker, start='2015-01-01', end='2023-01-01')
    return df[['Close']]

df = load_data(ticker)

if not df.empty:
    st.line_chart(df['Close'], use_container_width=True)
    st.write("Training model...")

    # Preprocessing
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(df)

    X_train, y_train = [], []
    for i in range(60, len(scaled_data)):
        X_train.append(scaled_data[i-60:i, 0])
        y_train.append(scaled_data[i, 0])

    X_train = np.array(X_train)
    y_train = np.array(y_train)
    X_train = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1))

    # LSTM Model
    model = Sequential()
    model.add(LSTM(units=50, return_sequences=True, input_shape=(X_train.shape[1], 1)))
    model.add(LSTM(units=50))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mean_squared_error')
    model.fit(X_train, y_train, epochs=5, batch_size=32, verbose=0)

    # Predict
    test_data = scaled_data[-80:]
    X_test = []
    for i in range(60, len(test_data)):
        X_test.append(test_data[i-60:i, 0])

    X_test = np.array(X_test)
    X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))
    predicted = model.predict(X_test)
    predicted = scaler.inverse_transform(predicted)

    actual = df[-len(predicted):]

    # Plot
    fig, ax = plt.subplots()
    ax.plot(actual.values, label="Actual Price")
    ax.plot(predicted, label="Predicted Price")
    ax.set_title(f"{ticker} Stock Price Prediction")
    ax.legend()
    st.pyplot(fig)
