# testa se o resultado se sustenta fora do split seed=7:
# 1) refaz split + grid com outras seeds
# 2) soma ruido gaussiano nas features do teste

import os
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, balanced_accuracy_score

import ajuda  # mesmo teste do projeto 01, com arvore, floresta e xgboost

os.makedirs("resultados", exist_ok=True)

SEEDS = range(10)
RUIDOS = [0, 0.05, 0.1, 0.2, 0.5]  # fracao do desvio padrao de cada feature


def por_seed(nome, X, y):
    linhas = []
    for seed in SEEDS:
        X_tr, X_te, y_tr, y_te = ajuda.split_padrao(X, y, seed=seed)
        for nome_m, g in ajuda.modelos().items():
            pred = g.fit(X_tr, y_tr).predict(X_te)
            linhas.append({
                "dataset": nome, "modelo": nome_m, "seed": seed,
                "f1_macro": f1_score(y_te, pred, average="macro"),
                "bal_acc": balanced_accuracy_score(y_te, pred),
            })
    return linhas


def por_ruido(nome, X, y):
    X_tr, X_te, y_tr, y_te = ajuda.split_padrao(X, y)
    desvio = X_tr.std().values
    rng = np.random.default_rng(0)
    linhas = []
    for nome_m, g in ajuda.modelos().items():
        g.fit(X_tr, y_tr)
        for r in RUIDOS:
            X_ruido = X_te + rng.normal(0, 1, X_te.shape) * desvio * r
            pred = g.predict(X_ruido)
            linhas.append({
                "dataset": nome, "modelo": nome_m, "ruido": r,
                "f1_macro": f1_score(y_te, pred, average="macro"),
                "bal_acc": balanced_accuracy_score(y_te, pred),
            })
    return linhas


X_cdc, y_cdc, _ = ajuda.carregar_cdc()
X_p, y_p, _, _ = ajuda.carregar_pumpkin()

seeds = pd.DataFrame(por_seed("cdc", X_cdc, y_cdc) + por_seed("pumpkin", X_p, y_p))
seeds.to_csv("resultados/melhorias_seeds.csv", index=False)
print("\nvariando a seed do split (media +- desvio em", len(SEEDS), "seeds):")
print(seeds.groupby(["dataset", "modelo"])[["f1_macro", "bal_acc"]].agg(["mean", "std"]).round(4))

ruido = pd.DataFrame(por_ruido("cdc", X_cdc, y_cdc) + por_ruido("pumpkin", X_p, y_p))
ruido.to_csv("resultados/melhorias_ruido.csv", index=False)
print("\nf1 macro com ruido no teste (fracao do desvio padrao):")
print(ruido.pivot_table(index=["dataset", "modelo"], columns="ruido", values="f1_macro").round(4))
