import random
import numpy as np
import pandas as pd
import csv
import pathlib as pLib

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

def SetSeeds():
    random.seed(42)
    np.random.seed(42)

def Load_Split():
    X,y = load_breast_cancer(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X,y,random_state=42, test_size=0.2)
    return X_train, X_test, y_train, y_test

def make_models():
      return {
          "logreg": LogisticRegression(max_iter=1000, random_state=42),
          "rf": RandomForestClassifier(n_estimators=100, random_state=42),
      }

if __name__ == "__main__":
    res_path = pLib.Path(__file__).resolve().parents[1] / "results/baseline_accuracy.csv"
    SetSeeds()
    X_train, X_test, y_train, y_test = Load_Split()
    models = make_models()
    rows = []
    for name, model in models.items():
        
        model.fit(X_train,y_train)
        acc = model.score(X_test,y_test,)
        print(name,acc)
        rows.append((name, f"{acc:.4f}"))

    with open(res_path , "w",newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["model", "test_accuracy"])
        writer.writerows(rows)
         

