import streamlit as st
import yfinance as yf
import pandas as pd 
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import seaborn as sns 


st.set_page_config(page_title="Portfolio Analyzer", layout="wide")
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
tickers = [ticker.strip().upper() for ticker in tickers_input.split(",")]

st.subheader("Portfolio Weights")
raw_weights = []
for ticker in tickers: 
        w = st.slider(f"{ticker} weight", 0, 100, 100 // len(tickers))
        raw_weights.append(w)
total = sum(raw_weights)
weights = np.array([w / total for w in raw_weights])

st.caption(f"Normalized weights: { {t: f'{w:.1%}' for t, w in zip(tickers, weights)} }")
plt.style.use("dark_background")

if st.button("Run Analysis"):
    try:
        data = yf.download(tickers + [benchmark], start=start_date)["Close"]
        returns = data.pct_change().dropna()

        portfolio_returns = returns[tickers].dot(weights)
        benchmark_returns = returns[benchmark]

        portfolio_cum = (1+ portfolio_returns).cumprod()
        benchmark_cum = (1+ benchmark_returns).cumprod()

        portfolio_vol = portfolio_returns.std() * np.sqrt(252)
        benchmark_vol = benchmark_returns.std() * np.sqrt(252)

        portfolio_sharpe = (portfolio_returns.mean() / portfolio_returns.std()) * np.sqrt(252)
        benchmark_sharpe = (benchmark_returns.mean() / benchmark_returns.std()) * np.sqrt(252)

        portfolio_total_return = portfolio_cum.iloc[-1] - 1
        benchmark_total_return = benchmark_cum.iloc[-1] - 1
        excess_return = portfolio_total_return - benchmark_total_return

        portfolio_running_max = portfolio_cum.cummax()
        portfolio_drawdown = (portfolio_cum / portfolio_running_max) - 1
        portfolio_max_drawdown = portfolio_drawdown.min()

        benchmark_running_max = benchmark_cum.cummax()
        benchmark_drawdown = (benchmark_cum / benchmark_running_max) - 1
        benchmark_max_drawdown = benchmark_drawdown.min()

        st.subheader("Performance Metrics")
        col1, col2, col3 = st.columns(3)
        col1.metric("Portfolio Return", f"{portfolio_total_return:.2%}")
        col2.metric("Benchmark Return", f"{benchmark_total_return:.2%}")
        col3.metric("Excess Return", f"{excess_return:.2%}")

        col4, col5, col6 = st.columns(3)
        col4.metric("Portfolio Volatility", f"{portfolio_vol:.2%}")
        col5.metric("Sharpe Ratio", f"{portfolio_sharpe:.2f}")
        col6.metric("Max Drawdown", f"{portfolio_max_drawdown:.2%}")

        st.subheader("Performance Summary")
        summary_df = pd.DataFrame({
             "Metric": ["Total Return", "Annualized Volatility", "Sharpe Ratio", "Max Drawdown"],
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
        fig, ax = plt. subplots(figsize=(10, 5))
        ax.plot(portfolio_cum, label ="Portfolio", color="#00FF9C")
        ax.plot(benchmark_cum, label="SPY", color="#FF6B6B")
        ax.legend()
        ax.set_title("Cumulative Returns")
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        plt.xticks(rotation=45)
        plt.tight_layout()
        st.pyplot(fig)

        st.subheader("Correlation Heatmap")
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        corr_matrix = returns[tickers]. corr()
        sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", ax=ax2)
        ax2.set_title("Stock Return Correlations")
        plt.tight_layout()
        st.pyplot(fig2)

        st.subheader("Rolling 30-Day Volatility")
        rolling_vol = returns[tickers].rolling(30). std() * np.sqrt(252)
        fig3, ax3 = plt.subplots(figsize=(10, 4))
        for ticker in tickers:
             ax3.plot(rolling_vol[ticker], label=ticker)
        ax3.legend()
        ax3.set_title("Rolling Annualized Volatility (30-Day)")
        ax3.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
        ax3.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        plt.xticks(rotation=45)
        plt.tight_layout()
        st.pyplot(fig3)

        st.subheader("Monte Carlo Simulation (500 Scenarios)")

        num_simulations = 500
        num_days = 252
        daily_mean = portfolio_returns.mean()
        daily_std = portfolio_returns.std()

        simulation_results = np.zeros((num_days, num_simulations))

        for i in range(num_simulations):
             daily_returns = np.random.normal(daily_mean, daily_std, num_days)
             simulation_results[:, i] = (1 + pd.Series(daily_returns)).cumprod().values
     
        fig4, ax4 = plt.subplots(figsize=(10, 5))

        for i in range(num_simulations):
             ax4.plot(simulation_results[:, i], color="#00FF9C", alpha=0.02)

        ax4.plot(np.percentile(simulation_results, 50, axis=1), color="white", linewidth=2,  label="Median")
        ax4.plot(np.percentile(simulation_results, 5,axis=1), color="#FF6B6B", linewidth=2, label="5th Percentile")
        ax4.plot(np.percentile(simulation_results, 95, axis=1), color="#00BFFF", linewidth=2, label="95th Percentile")

        ax4.legend()
        ax4.set_title("Monte Carlo Simulation - 1 Year Forward")
        ax4.set_xlabel("Trading Days")
        ax4.set_ylabel("Portfolio Value (Starting at 1.0)")
        plt.tight_layout()
        st.pyplot(fig4)




    except Exception as e:
         st.error(f"Something went wrong: {e}")

