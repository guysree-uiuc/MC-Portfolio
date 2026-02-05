import pandas as pd
import numpy as np
import datetime as dt
import matplotlib.pyplot as plt
import yfinance as yf

# import stock data

def getData(stocks, start, end):
    stockData = yf.download(stocks, start=start, end=end)
    stockData = stockData['Close']
    returns = stockData.pct_change()
    meanReturns = returns.mean()
    covMatrix = returns.cov()
    
    return meanReturns, covMatrix

# Selection of stocks and time frame
stocks = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA']
endDate = dt.datetime.now()
startDate = endDate - dt.timedelta(days=800)

meanReturns, covMatrix = getData(stocks, startDate, endDate)

# assign weights
weights = np.random.random(len(meanReturns))
weights /= np.sum(weights)

# Monte Carlo Simulation


mc_sims = 5000 # no. of sims
T = 100 # in days

meanM = np.full(shape=(T, len(weights)), fill_value = meanReturns)
meanM = meanM.T

portfolio_sims = np.full(shape=(T, mc_sims), fill_value=0.0)

initialPortfolio = 10000 # initial value

for m in range(0, mc_sims):
    Z = np.random.normal(size=(T, len(weights)))
    L = np.linalg.cholesky(covMatrix)

    dailyReturns = meanM + np.inner(L, Z)

    portfolio_sims[:,m] = np.cumprod(np.inner(weights, dailyReturns.T) + 1) * initialPortfolio

# Plotting the result as a density map

ending_values = portfolio_sims[-1, :]
sim_returns = (ending_values - initialPortfolio) / initialPortfolio
sim_volatility = np.std(np.diff(portfolio_sims, axis=0) / portfolio_sims[:-1, :], axis=0) * np.sqrt(252)

plt.figure(figsize=(10, 6))
hb = plt.hexbin(sim_volatility, sim_returns, gridsize=40, cmap='inferno', mincnt=1)
cb = plt.colorbar(hb)
cb.set_label('Count of Simulations')

plt.title(f'Monte Carlo Simulation Density ({mc_sims} runs)')
plt.xlabel('Annualized Volatility (Risk)')
plt.ylabel('Total Portfolio Return')

plt.grid(True, alpha=0.3)
plt.show()


'''
plt.plot(portfolio_sims)
plt.ylabel('Portfolio Value ($)')
plt.xlabel('Days')
plt.title('MC Simulation of Stock Portfolio')
plt.show()
'''
'''
Future plans for the project:
- Implement Value at Risk and Conditional Value at Risk
- Compare the methods
'''