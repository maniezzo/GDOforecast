# mklink /J BESODRO ..\BESODRO
import optuna
import sys, os, random, json
import numpy as np
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
sys.path.insert(0, PROJECT_DIR)
from BESODRO.BESOdroModel import go_BESOdro, oa_probabilities
from BESODRO.generateArtificial import go_artificial


# Define an objective function to be minimized.
def objective(trial):
   gamma = trial.suggest_float('gamma', 0.5, 2, log=True)
   mu    = trial.suggest_float('mu', 0.5, 2, log=True)
   kappa = trial.suggest_float('kappa', 1, 4, log=True)
   m = trial.suggest_int('m', 20, 100)
   d = trial.suggest_int('d', 10, 40)
   boots, history, h, pOA, cost, cap, testBoost, test = go_artificial(numCustomers, numCenters, numscen, totdispfact, seed, gamma=gamma, mu=mu, kappa=kappa)
   #categvar = trial.suggest_categorical('classifier', ['SVR', 'RandomForest'])
   true_cost = go_BESOdro(np.array(history).T, pOA, h, b, cost.T, cap, m, d, numscen, numCustomers, seed, test, maxt)
   
   return true_cost  # An objective value linked with the Trial object.

if __name__ == '__main__':
   # configuring BESO SAA
   with open('config.json') as jconf:
      conf = json.load(jconf)
   print(conf)
   numscen   = conf["numscen"]
   numCustomers = conf["numCustomers"]
   numCenters   = conf["numCenters"]
   seed      = conf["seed"]
   isUseCase = conf["isUseCase"]
   numRep    = conf["numRep"]
   maxt      = conf["maxt"] # max solver CPU time
   totdispfact = conf["totdispfact"] # fattore disponibilita' rispetto richieste
   b = conf["b"]  # num centri che servono
   h = conf["h"]  # handling cost
   m = conf["m"]  # num distribuzioni
   d = conf["d"]  # num draws per distribuzione
   gamma   = conf["gamma"] # risk-avertness del decisore
   mu      = conf["mu"] # attenzione a scenari sfaveroveli
   kappa   = conf["kappa"]
   np.random.seed(seed)
   random.seed(seed)
   
   study = optuna.create_study()  # Create a new minimization study.
   study.optimize(objective, n_trials=250)  # Invoke optimization of the objective function.