import numpy as np
from scipy.signal import lfilter
from statsmodels.regression.linear_model import yule_walker
from statsmodels.tsa.ar_model import AutoReg

def prewhiten(x, s=12, p=2):
   #Remove linear trend + seasonal means, then whiten with AR(p)
   t = np.arange(len(x))
   trend = np.polyfit(t, x, 1)  # linear trend coefficients
   r = x - np.polyval(trend, t)
   seas = np.array([r[t % s == k].mean() for k in range(s)])
   r = r - seas[t % s]  # deseasoned residual
   phi = yule_walker(r, order=p, method="mle")[0]
   a = np.r_[1.0, -phi]  # AR polynomial A(z)
   e = lfilter(a, [1.0], r)  # white residuals
   return e, (trend, seas, a)

def recolor(e, params):
   #inverse of prewhiten: undo AR, add seasonality and trend back
   trend, seas, a = params
   t = np.arange(len(e))
   r = lfilter([1.0], a, e)
   return r + seas[t % len(seas)] + np.polyval(trend, t)


# AR(p) rolling
def ar_rolling_forecast(y, p, n_forecast, trend="c"):
    """
    Rolling multi-step forecast using an AR(p) model.
    Parameters
        y : array-like,         Observed time series.
        p : int,         Autoregressive order.
        n_forecast : int,         Number of successive future observations to forecast.
        trend : str, default="c". Deterministic terms: "n" = none, "c" = constant, "ct" = constant and trend.
    Returns
        numpy.ndarray: Array containing n_forecast predictions.
    """
    y = np.asarray(y, dtype=float)

    if y.ndim != 1: raise ValueError("y must be one-dimensional")
    if p < 1:       raise ValueError("p must be at least 1")
    if n_forecast < 1: raise ValueError("n_forecast must be at least 1")
    if len(y) <= p:    raise ValueError("The series must contain more observations than p")

    history = list(y)
    forecasts = []

    for _ in range(n_forecast):
        model = AutoReg(history, lags=p, trend=trend).fit()
        next_value = model.predict(start=len(history), end=len(history) )[0]
        forecasts.append(next_value)
        history.append(next_value)

    return np.asarray(np.ceil(forecasts)) # numero di pallet intero


# calcolo objective-aware probs, log space per tenere gamma significativo
def oa_probabilities(g, gamma, wCust=None):
   """calcola objective-aware probabilities p^OA_s
   gamma: Relative weight of a scenario costing one standard deviation more
   -log 2: Half the weight
   0: Equal weight
   +log 2: Twice the weight
   wCust: pesi dei customer
   """
   g = np.asarray(g, dtype=float)
   if g.ndim != 1 or g.size == 0 or not np.all(np.isfinite(g)):
      raise ValueError("g must be a nonempty vector of finite scores.")

   if wCust is None:
      wCust = np.ones(g.size)  # Uniform baseline, no preferred customer
   else:
      wCust = np.asarray(wCust, dtype=float)
      if (wCust.shape != g.shape or not np.all(np.isfinite(wCust))
              or np.any(wCust < 0) or not np.any(wCust > 0)):
         raise ValueError("a must match g, be nonnegative, and have positive mass")

   sd = g.std(ddof=0)
   g_scaled = (g - g.mean()) / sd if sd > 0 else np.zeros_like(g)

   # log space to avoid exponential overflow
   positive = wCust > 0
   log_weights = np.log(wCust[positive]) + gamma * g_scaled[positive]
   weights = np.exp(log_weights - log_weights.max())

   p = np.zeros_like(g)
   p[positive] = weights / weights.sum()
   return p

# forecast 3 months ahead
def forecast_month48(y):
   if len(y) != 45:
      raise ValueError(f"Expected 45 training months, got {len(y)}")

   z, model = prewhiten(y, period=12, relative=True)
   fit = AutoReg(z, lags=1, trend="c", seasonal=False).fit()
   z_hat = fit.forecast(steps=3)
   y_hat = recolor(z_hat, model, start=len(y))[-1]
   return int(np.rint(y_hat))