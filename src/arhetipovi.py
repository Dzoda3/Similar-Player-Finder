import pandas as pd
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from src.podaci import dohvati_podatke_za_poziciju

KLASTERI = {
    "DF": 4,
    "MF": 4,
    "FW": 4
}

ARHETIPOVI = {
    "DF": {
        "Ball-Playing CB": {"PrgP_per90": 0.8, "PrgC_per90": -0.3, "Touches_per90": 1.0, "Pass_completion_rate": 0.9},
        "Destroyer CB": {"Clr_per90": 1, "Blocks_per90": 1.0, "Int_per90": 0.5, "PrgP_per90": -0.8, "PrgC_per90": -0.8},
        "Attacking Fullback": {"PrgP_per90": 0.8, "PrgC_per90": 1.0, "Touches_per90": 0.8, "Recov_per90": 0.5, "Clr_per90": -0.8},
        "Defensive Fullback": {"Tkl_per90": 1.0, "TklW_per90": 1.0, "Int_per90": 0.6, "Recov_per90": 0.6, "Touches_per90": -0.3}
    },
    "MF": {
        "Holding Midfielder": {"Tkl_per90": 1.0, "Int_per90": 1.0, "Blocks_per90": 1.0, "Gls_per90": -0.8, "xG_per90": -0.8},
        "Deep-Lying Playmaker": {"PrgP_per90": 1.0, "Touches_per90": 1.0, "Pass_completion_rate": 1.0, "Carries_per90": 0.6, "xG_per90": -0.5},
        "Box-to-Box": {"Recov_per90": 0.8, "PrgC_per90": 0.6, "Tkl_per90": 0.5, "xA_per90": 0.4, "xG_per90": 0.4},
        "Attacking Midfielder": {"Gls_per90": 1.0, "Ast_per90": 1.0, "xG_per90": 1.0, "xA_per90": 1.0, "KP_per90": 1.0, "PPA_per90": 1.0}
    },
    "FW": {
        "Poacher / Finisher": {"Gls_per90": 1.0, "xG_per90": 1.0, "npxG_per90": 1.0, "Touches_per90": -0.6, "KP_per90": -0.8, "PrgC_per90": -0.8, "Pass_completion_rate": -0.5},
        "Complete Forward": {"Gls_per90": 0.7, "xG_per90": 0.7, "Ast_per90": 0.6, "xA_per90": 0.5, "KP_per90": 0.4, "Tkl_per90": 0.3,"PrgC_per90": -0.2},
        "Inside Forward": {"Gls_per90": 1.0, "xG_per90": 1.0, "npxG_per90": 1.0, "PrgC_per90": 0.9, "PrgR_per90": 1.0, "PPA_per90": 0.8, "Touches_per90": 0.6},
        "Creative Winger": {"KP_per90": 1.0, "xA_per90": 1.0, "Ast_per90": 0.8, "PPA_per90": 0.8, "PrgC_per90": 0.9, "Gls_per90": -0.7, "xG_per90": -0.8, "npxG_per90": -0.8}
    }
}

def tezine_za_arhetipove(pozicija: str, arhetip: str, kolone: list[str]) -> np.ndarray:
    arhetipovi = ARHETIPOVI.get(pozicija, {})
    tezine = arhetipovi.get(arhetip, {})
    if not tezine:
        return np.ones(len(kolone))

    return np.array([max(0.3, abs(tezine.get(kolona, 0.0))) for kolona in kolone])

def imenuj_klastere(pozicija: str, centroidi: np.ndarray, kolone: list[str]) -> dict[int, str]:
    arhetipovi = ARHETIPOVI.get(pozicija, {})
    imena = list(arhetipovi.keys())
    k = centroidi.shape[0]

    if len(imena) < k:
        labele = {}
        for centroid in range(k):
            indeks = np.argsort(centroidi[centroid])[::-1][:2]
            najbolja_statistika = [kolone[i].replace("_per90", "") for i in indeks]
            labele[centroid] = f"{pozicija}: High {' & '.join(najbolja_statistika)}"
        return labele

    skor = np.zeros((k, len(imena)))
    for centroid in range(k):
        for tezina, naziv in enumerate(imena):
            tezine = np.array([arhetipovi[naziv].get(col, 0.0) for col in kolone])
            norm = np.linalg.norm(tezine)
            if norm > 0:
                skor[centroid, tezina] = float(np.dot(centroidi[centroid], tezine / norm))

    red, kolona = linear_sum_assignment(-skor)
    return {int(r): imena[int(c)] for r, c in zip(red, kolona)}

def pronadji_arhetipove(podaci: pd.DataFrame) -> pd.DataFrame:
    podaci = podaci.copy()
    podaci["Cluster"] = -1
    podaci["Archetype"] = None

    for pozicija, k in KLASTERI.items():
        maska = podaci["Position"] == pozicija
        if maska.sum() < k:
            continue

        podaci_po_poziciji = dohvati_podatke_za_poziciju(pozicija)
        skejler = StandardScaler()
        skalirano = skejler.fit_transform(podaci.loc[maska, podaci_po_poziciji])

        km = KMeans(n_clusters=k, random_state=42)
        klaster = km.fit_predict(skalirano)
        podaci.loc[maska, "Cluster"] = klaster

        labele = imenuj_klastere(pozicija, km.cluster_centers_, podaci_po_poziciji)
        podaci.loc[maska, "Archetype"] = [labele.get(k, f"{pozicija}_Archetype_{k}") for k in klaster]

    return podaci

def odredi_klastere(podaci: pd.DataFrame, pozicija: str) -> pd.DataFrame:
    sub = podaci[(podaci["Position"] == pozicija) & (podaci["Cluster"] >= 0)]
    kolone = dohvati_podatke_za_poziciju(pozicija)
    if sub.empty or not kolone:
        return pd.DataFrame()

    obrazlozenje = sub.groupby("Cluster")[kolone].mean().round(2)
    arhetipovi = sub.groupby("Cluster")["Archetype"].first()
    primeri = (
        sub.sort_values("Min", ascending=False)
        .groupby("Cluster")["Player"]
        .apply(lambda s: ", ".join(s.head(3)))
    )

    obrazlozenje.insert(0, "Archetype", arhetipovi)
    obrazlozenje["Examples"] = primeri
    return obrazlozenje