import numpy as np
import pandas as pd
import yfinance as yf
from arch import arch_model
import matplotlib.pyplot as plt

plt.style.use("seaborn-v0_8")
ticker = "^GSPC"
start_date = "2003-01-01"
end_date = "2008-12-31"

df = yf.download(ticker, start=start_date, end=end_date, progress=False)
df = df.dropna()


df["r"] = np.log(df["Close"]).diff()
df = df.dropna()

scale = 100
r_scaled = df["r"] * scale


garch = arch_model(
    r_scaled,
    vol="Garch",
    p=1,
    q=1,
    mean="Zero"
)

res_garch = garch.fit(disp="off")
def GARCH_coef():
    return res_garch.params["alpha[1]"], res_garch.params["beta[1]"]
egarch = arch_model(
    r_scaled,
    vol="EGarch",
    p=1,
    o=1,
    q=1,
    mean="Zero"
)

res_egarch = egarch.fit(disp="off")
def EGARCH_coef():
    return res_egarch.params["alpha[1]"], res_egarch.params["gamma[1]"]



df["r"] = np.log(df["Close"]).diff()
df = df.dropna()

