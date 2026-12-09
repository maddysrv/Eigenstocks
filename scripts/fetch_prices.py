"""Run this on YOUR machine (Yahoo is blocked in the build workspace).
Writes data/prices.csv. Usage: python scripts/fetch_prices.py
"""
import yfinance as yf, pandas as pd
TICKERS = """AAPL MSFT AMZN GOOGL META NVDA JPM BAC WFC GS MS C XOM CVX COP SLB OXY
JNJ PFE MRK ABT LLY UNH CVS MDT PG KO PEP WMT COST MCD NKE HD LOW TGT DIS CMCSA
T VZ CSCO ORCL INTC IBM TXN QCOM HON GE CAT DE BA LMT RTX UPS FDX UNP MMM
NEE DUK SO D AEP LIN APD SHW ECL DOW AMGN GILD BMY ADBE CRM AXP USB PNC SCHW""".split()
px = yf.download(TICKERS, start="2015-01-01", auto_adjust=True, progress=False)["Close"]
px = px.dropna(axis=1, thresh=int(0.98*len(px))).ffill().dropna()
px.to_csv("data/prices.csv"); print(px.shape, "saved to data/prices.csv")
