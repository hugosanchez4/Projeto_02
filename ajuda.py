# mesmas funcoes do projeto 01, so o que esse projeto usa

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


def carregar_cdc(caminho="dados/cdc_diabetes_amostra.csv"):
    df = pd.read_csv(caminho)
    y = df["Diabetes_binary"].astype(int)
    X = df.drop(columns=["Diabetes_binary"])
    return X, y, df


def carregar_pumpkin(caminho="dados/pumpkin_seeds.csv"):
    df = pd.read_csv(caminho)
    le = LabelEncoder()
    y = le.fit_transform(df["SeedType"])
    X = df.drop(columns=["SeedType"])
    return X, y, df, le


def split_padrao(X, y, teste=0.25, seed=7):
    # mesma seed e mesma fracao do projeto 01
    return train_test_split(X, y, test_size=teste, random_state=seed, stratify=y)


def metricas(y_true, y_pred, nome="modelo"):
    # weighted por causa do desbalanceamento do cdc
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    # macro e balanceada tratam as classes igual, a weighted esconde a classe rara
    f1_mac = f1_score(y_true, y_pred, average="macro", zero_division=0)
    bal = balanced_accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)
    print("----", nome, "----")
    print("acuracia:", round(acc, 4))
    print("precisao:", round(prec, 4))
    print("revocacao:", round(rec, 4))
    print("f1:", round(f1, 4))
    print("f1 macro:", round(f1_mac, 4))
    print("acuracia balanceada:", round(bal, 4))
    print("matriz confusao:\n", cm)
    return {"modelo": nome, "acc": acc, "prec": prec, "rec": rec, "f1": f1, "f1_macro": f1_mac, "bal_acc": bal, "cm": cm}


def plot_matriz_hatch(cm, labels, titulo, saida):
    fig, ax = plt.subplots(figsize=(5, 4))
    n = cm.shape[0]
    hatches = ["///", "xxx", "...", "\\\\\\"]
    cores = ["orange", "teal", "gold", "steelblue"]
    for i in range(n):
        for j in range(n):
            rect = plt.Rectangle(
                (j, n - 1 - i),
                1,
                1,
                facecolor=cores[(i * n + j) % len(cores)],
                edgecolor="black",
                hatch=hatches[(i * n + j) % len(hatches)],
                alpha=0.8,
            )
            ax.add_patch(rect)
            ax.text(
                j + 0.5,
                n - 1 - i + 0.5,
                str(cm[i, j]),
                ha="center",
                va="center",
                fontsize=12,
                color="black",
            )
    ax.set_xlim(0, n)
    ax.set_ylim(0, n)
    ax.set_xticks(np.arange(n) + 0.5)
    ax.set_yticks(np.arange(n) + 0.5)
    ax.set_xticklabels(labels)
    ax.set_yticklabels(list(reversed(labels)))
    ax.set_xlabel("predito")
    ax.set_ylabel("real")
    ax.set_title(titulo)
    ax.set_aspect("equal")
    plt.tight_layout()
    plt.savefig(saida, dpi=120)
    plt.close()
    print("salvei", saida)


def sem_cm(linha):
    return {k: v for k, v in linha.items() if k != "cm"}


def plot_stream_metricas(df_res, saida):
    # metricas empilhadas, igual ao projeto 01
    metricas_cols = ["acc", "prec", "rec", "f1"]
    modelos = df_res["modelo"].tolist()
    vals = np.array(df_res[metricas_cols].values.T, dtype=float)
    cum = np.cumsum(vals, axis=0)
    mid = cum[-1] / 2.0
    lower = cum - vals - mid
    upper = cum - mid

    fig, ax = plt.subplots(figsize=(8, 4.5))
    xs = np.arange(len(modelos))
    for i, m in enumerate(metricas_cols):
        ax.fill_between(xs, lower[i], upper[i], label=m, alpha=0.85)
    ax.set_xticks(xs)
    ax.set_xticklabels(modelos, rotation=15)
    ax.set_title("metricas empilhadas")
    ax.legend()
    plt.tight_layout()
    plt.savefig(saida, dpi=120)
    plt.close()
    print("salvei", saida)


def plot_circulo_confusao(cm, labels, titulo, saida):
    # corda da matriz de confusao (pycirclize), igual ao projeto 01
    from pycirclize import Circos

    names = [str(x) for x in labels]
    matrix = pd.DataFrame(cm, index=names, columns=names)
    circos = Circos.initialize_from_matrix(
        matrix,
        space=3,
        r_lim=(80, 100),
        cmap="tab10",
        label_kws=dict(size=10),
        link_kws=dict(direction=1, ec="black", lw=0.4),
    )
    fig = circos.plotfig()
    fig.suptitle(titulo)
    fig.savefig(saida, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print("salvei", saida)


def modelos():
    # buscas usadas nos scripts de cada metodo e em melhorias.py, num lugar so
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
    from xgboost import XGBClassifier

    arvore = GridSearchCV(
        DecisionTreeClassifier(random_state=7),
        {
            "criterion": ["gini", "entropy"],
            "max_depth": [2, 4, 6, 8, 12, None],
            "min_samples_leaf": [1, 5, 20],
        },
        cv=3,
        scoring="f1_weighted",
        n_jobs=-1,
    )
    floresta = RandomizedSearchCV(
        RandomForestClassifier(random_state=7, n_jobs=1),
        {
            "n_estimators": [50, 100, 200, 300],
            "max_depth": [4, 8, 12, 16, None],
            "max_features": ["sqrt", "log2", 0.5],
            "min_samples_leaf": [1, 2, 5, 10],
        },
        n_iter=12,
        cv=3,
        scoring="f1_weighted",
        random_state=7,
        n_jobs=-1,
    )
    xgb = RandomizedSearchCV(
        XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            random_state=7,
            n_jobs=1,
            verbosity=0,
        ),
        {
            "n_estimators": [50, 100, 200, 300],
            "learning_rate": [0.03, 0.1, 0.2],
            "max_depth": [3, 4, 6, 8],
            "subsample": [0.6, 0.8, 1.0],
        },
        n_iter=12,
        cv=3,
        scoring="f1_weighted",
        random_state=7,
        n_jobs=-1,
    )
    return {"Arvore": arvore, "Floresta": floresta, "XGBoost": xgb}
