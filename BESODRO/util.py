import math, numpy as np
from statsmodels.tsa.ar_model import AutoReg
from scipy.optimize import minimize_scalar

def prewhiten(y, period=12, relative=True):
   """Linear trend + multiplicative seasonality, with optional AR forecasting.
   This removes deterministic structure, not serial dependence.
   The returned z will be an input to an AR model.
   No logarithm of y is taken. Assumptions: regularly sampled positive data,
   an approximately linear trend, and a repeating seasonal multiplier profile.
       relative=True:  y[t] = (a + b*t) * S[t % period] * (1 + z[t])
       relative=False: y[t] = (a + b*t) * S[t % period] + z[t]

   Use relative residuals when remainder fluctuations scale with the baseline;
   use absolute residuals when their magnitude is approximately constant.
   Stationarity and forecast quality must be assessed on the actual data.
   Fit the decomposition and AR afresh at each training origin in validation.
   """
   y = np.asarray(y, dtype=float)
   if y.ndim != 1 or period < 2 or len(y) < 2 * period:
      raise ValueError("The series needs to have at least two full seasonal cycles")
   if not np.all(np.isfinite(y) & (y > 0)):
      raise ValueError("Demand must be positive and finite")

   def monthly_levels(trend):
      return (np.bincount(phase, weights=trend * y) /
              np.bincount(phase, weights=trend ** 2))

   def loss(b):
      trend = 1 + b * t
      return np.sum((y - trend * monthly_levels(trend)[phase]) ** 2)

   t = np.linspace(-1, 1, len(y))
   phase = np.arange(len(y)) % period

   fit = minimize_scalar(loss, bounds=(-1, 1), method="bounded")
   if not fit.success:
      raise RuntimeError(fit.message)
   b = fit.x
   levels = monthly_levels(1 + b * t)
   baseline = (1 + b * t) * levels[phase]
   model = dict(level=(1 - b) * levels.mean(),
                slope=2 * b * levels.mean() / (len(y) - 1),
                seasonal=levels / levels.mean(), period=period,
                n_train=len(y), relative=relative)
   return (y / baseline - 1 if relative else y - baseline), model

def recolor(z, model, *, start=0):
   """Restore historical values or forecasts to the original scale.
   For historical reconstruction, use start=0 (default).
   For forecasts immediately after training, use start=model['n_train'].
   More generally start is a zero-based index on the ORIGINAL time axis.
   Future trend is extrapolated linearly and seasonal multipliers repeat.
   An AR forecast can violate positivity; this raises instead of clipping.
   No AR filtering or integration is done here; z must already be forecast.
   """
   z = np.asarray(z, dtype=float)
   if z.ndim != 1 or not np.all(np.isfinite(z)):
      raise ValueError("z must be a finite one-dimensional array")
   if isinstance(start, bool) or not isinstance(start, (int, np.integer)) or start < 0:
      raise ValueError("start must be a nonnegative integer")

   t = start + np.arange(len(z))
   trend = model["level"] + model["slope"] * t
   if np.any(trend <= 0) or not np.all(np.isfinite(trend)):
      raise ValueError("The fitted trend must stay positive and finite")

   baseline = trend * model["seasonal"][t % model["period"]]
   y = baseline * (1 + z) if model["relative"] else baseline + z
   if np.any(y <= 0) or not np.all(np.isfinite(y)):
      raise ValueError("Recoloring produced a nonpositive or nonfinite value")
   return y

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
   gamma: peso di uno scenario che costa una standard deviation in più
   -log 2: Half the weight
   0: Equal weight
   +log 2: Twice the weight
   wCust: peso di ciascun customer
   """
   gamma = math.log(gamma)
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
   return int(np.ceil(y_hat))