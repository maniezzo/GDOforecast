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

# calcolo objective-aware probs, log space per tenere parametri significativo
def oa_probabilities(f, g, mu, gamma):
   """Calcola p_s^OA proporzionale a mu**f_s * gamma**g_s.

   f, g: domanda totale e costo di trasporto standardizzati per scenario.
   mu, gamma: moltiplicatori del peso relativo per un aumento di una
   deviazione standard della domanda o del costo, a parità dell'altro.
   1 = neutro, 2 = peso doppio, 0.5 = peso dimezzato.
   """
   f = np.asarray(f, dtype=float)
   g = np.asarray(g, dtype=float)

   if f.ndim != 1 or f.size == 0 or f.shape != g.shape:
      raise ValueError("f and g must be nonempty vectors of the same length.")
   if not (np.isfinite(f).all() and np.isfinite(g).all()):
      raise ValueError("Scenario scores must be finite.")
   if not (np.isfinite(mu) and mu > 0 and np.isfinite(gamma) and gamma > 0):
      raise ValueError("mu and gamma must be finite and strictly positive.")

   score = np.log(mu) * f + np.log(gamma) * g
   weights = np.exp(score - score.max())
   pOA = weights / weights.sum()
   return pOA

# forecast 3 months ahead
def forecast_month48(y):
   if len(y) != 45:
      raise ValueError(f"Expected 45 training months, got {len(y)}")

   z, model = prewhiten(y, period=12, relative=True)
   fit = AutoReg(z, lags=1, trend="c", seasonal=False).fit()
   z_hat = fit.forecast(steps=3)
   y_hat = recolor(z_hat, model, start=len(y))[-1]
   return int(np.ceil(y_hat))