import streamlit as st
import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.dates as mdates
st.title("Portfolio Performance Analyzer")
tickers_input = st.text_input(
    "Enter stock tickers seperated by commas",
    "AAPL, MSFT, NVDA, GOOGL"  
)
start_date = st.date_input(
    "Start date",
    value=pd.to_datetime("2023-01-01")
)
benchmark = "SPY"
tickers = [ticker.strip().upper () for ticker in tickers_input.split(",")]
if st.button ("Run Analysis"):
    data = yf.download(tickers+[benchmark], start=start_date)["Close"]
    returns = data.pct_change().dropna()

    portfolio_returns = returns[tickers].mean(axis=1)
    benchmark_returns = returns[benchmark]

    portfolio_cum = (1 + portfolio_returns).cumprod()
    benchmark_cum = (1 + benchmark_returns).cumprod()

    portfolio_vol = portfolio_returns.std() * np.sqrt(252)
    benchmark_vol = benchmark_returns.std() * np.sqrt(252)

    portfolio_sharpe = (portfolio_returns.mean()/ portfolio_returns.std()) * np.sqrt(252)
    benchmark_sharpe = (benchmark_returns.mean()/ benchmark_returns.std()) * np.sqrt(252)

    portfolio_total_return = portfolio_cum.iloc[-1] - 1
    benchmark_total_return = benchmark_cum.iloc[-1] - 1
    excess_return = portfolio_total_return - benchmark_total_return

    portfolio_running_max = portfolio_cum.cummax()
    benchmark_running_max = benchmark_cum.cummax()

    portfolio_drawdown = (portfolio_cum/ portfolio_running_max) - 1
    benchmark_drawdown = (benchmark_cum/ benchmark_running_max) - 1
    
    portfolio_max_drawdown = portfolio_drawdown.min()
    benchmark_max_drawdown = benchmark_drawdown.min()

    st.subheader("Performance Metrics")

    col1, col2, col3 = st.columns(3)
    col1.metric("Portfolio Return" , f"{portfolio_total_return:.2%}")
    col2.metric("Benchmark Return", f"{benchmark_total_return:.2%}")
    col3.metric("Excess Return", f"{excess_return:.2%}")

    col4, col5, col6 = st.columns(3)

    col4.metric("Portfolio Volatility", f"{portfolio_vol:.2%}")
    col5.metric("Sharpe Ratio", f"{portfolio_sharpe:.2f}")
    col6.metric("Max Drawdown", f"{portfolio_max_drawdown:.2%}")

    st.subheader("Performance Summary Table")

    summary_df = pd.DataFrame({
        "Metric": [
            "Total Return",
            "Annualized Volatility",
            "Sharpe Ratio",
            "Max Drawdown"
        ],
        "Portfolio": [
            f"{portfolio_total_return:.2%}",
            f"{portfolio_vol:.2%}",
            f"{portfolio_sharpe:.2f}",
            f"{portfolio_max_drawdown:.2%}"
        ],
        "SPY": [
            f"{benchmark_total_return:.2%}",
            f"{benchmark_vol:.2%}",
            f"{benchmark_sharpe:.2f}",
            f"{benchmark_max_drawdown:.2%}"
        ]
    })

    st.dataframe(summary_df, use_container_width=True)

    st.subheader("Portfolio vs Benchmark")

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(portfolio_cum, label="Portfolio")
    ax.plot(benchmark_cum, label="SPY")

    ax.legend()
    ax.set_title("CUmlative Returns")

    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    plt.xticks(rotation=45)
    plt.tight_layout()

    st.pyplot(fig)

    