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
   boots, history, h, pOA, cost, cap, testBoost, test = go_artificial(numCustomers, numCenters, numscen, seed, gamma)
   #categvar = trial.suggest_categorical('classifier', ['SVR', 'RandomForest'])
   m = trial.suggest_int('m', 20, 100)
   d = trial.suggest_int('m', 10, 40)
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
   totdisp   = conf["totdisp"]
   seed      = conf["seed"]
   isUseCase = conf["isUseCase"]
   numRep    = conf["numRep"]
   maxt      = conf["maxt"] # max solver CPU time
   b = conf["b"]  # num centri che servono
   h = conf["h"]  # handling cost, for the use case
   m = conf["m"]  # num distribuzioni
   d = conf["d"]  # num draws per distribuzione
   gamma   = conf["gamma"] # risk-avertness del decisore
   np.random.seed(seed)
   random.seed(seed)
   
   study = optuna.create_study()  # Create a new minimization study.
   study.optimize(objective, n_trials=500)  # Invoke optimization of the objective function.