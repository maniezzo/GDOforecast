import numpy as np, pandas as pd, os
from util import prewhiten,recolor,ar_rolling_forecast, forecast_month48
# librerie per il problema di trasporto
from scipy.optimize import linprog
from scipy.sparse import kron, eye, csr_matrix

# legge i dati per il problema di trasporto
def read_TPdata(numscen):
   numCustomers = 52
   # legge i costi
   dfcost = pd.read_csv("costs.csv")
   cost = np.array(dfcost.values)
   # legge le capacita
   cap = pd.read_csv("capacities.csv", header=None).values.flatten()
   req = []
   for s in range(numscen):
      # calcola le richieste per ogni bootstrap (scenario)
      print(f"Scenario {s}")
      _req = []
      for i in range(numCustomers):
         # leggo serie bbotstapped e costruisco lo scenario
         df = pd.read_csv(f"../boostset/boost{i}.csv",header=None)
         x = df.iloc[s,:].to_numpy()
         r = forecast_month48(df.iloc[s, :].to_numpy())
         _req.append(r)
      req.append( np.array(_req))
   return cost, cap, np.array(req)

def compute_transport(numscen, dummy_unit_cost=None):
   """
   Return scenario requests and costs, including any dummy-depot penalty.
   dummy_unit_cost: a common charge per unit of aggregate shortfall.
   By default it is ten times the largest absolute real arc cost (at least 10).
   Real depots have first priority for any nonnegative penalty.
   """
   cost, cap, reqGlob = read_TPdata(numscen)
   if dummy_unit_cost is None:
      dummy_unit_cost = 10.0 * max(1.0, np.abs(cost).max())
   if not np.isscalar(dummy_unit_cost) or not np.isfinite(dummy_unit_cost) or dummy_unit_cost < 0:
      raise ValueError("dummy_unit_cost must be a finite nonnegative scalar")

   np.savetxt(f"../boostset/req{numscen}.csv", reqGlob, delimiter=",", fmt="%.0f")

   # vettore dei costi di trasporto per ogni scenario
   gs = []

   for s in range(numscen):
      req = reqGlob[s]
      shortfall = max(0.0, req.sum() - cap.sum())
      scenario_cap = cap
      scenario_cost = cost
      if shortfall > 0:
         scenario_cap = np.append(cap, shortfall)
         # Il flusso dummy è fissato dal deficit: il suo costo è una costante.
         scenario_cost = np.vstack((cost, np.zeros(cost.shape[1])))
      m, n = scenario_cost.shape

      ones_n = csr_matrix(np.ones((1, n)))
      ones_m = csr_matrix(np.ones((1, m)))
      A_ub = kron(eye(m), ones_n)  # each server: sum_j x_ij <= cap_i
      A_eq = kron(ones_m, eye(n))  # each client: sum_i x_ij == req_j

      res = linprog(scenario_cost.ravel(), A_ub=A_ub, b_ub=scenario_cap, A_eq=A_eq, b_eq=req,
                    bounds=(0, None), method="highs")
      if not res.success:
         raise RuntimeError(res.message)
      gs.append(res.fun + dummy_unit_cost * shortfall)
   # salva costi e richieste su file csv
   #with open(f"transpCosts{numscen}.csv", "w") as f:
   #   f.write(",".join(str(g) for g in gs))
   return reqGlob,np.array(gs)

