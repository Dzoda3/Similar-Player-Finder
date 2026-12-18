import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from src.podaci import dohvati_podatke_za_poziciju

KLASTERI = {
    "DF": 3,
    "MF": 4,
    "FW": 3
}

ARHETIPOVI: dict[str, dict[int, str]] = {
    "DF": {},
    "MF": {},
    "FW": {}
}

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

        labele = ARHETIPOVI.get(pozicija, {})
        podaci.loc[maska, "Archetype"] = [labele.get(k, f"{pozicija}_Archetype_{k}") for k in klaster]

    return podaci

def odredi_klastere(podaci: pd.DataFrame, pozicija: str) -> pd.DataFrame:
    sub = podaci[podaci["Position"] == pozicija]
    podaci_za_poziciju = dohvati_podatke_za_poziciju(pozicija)
    obrazlozenje = sub.groupby("Cluster")[podaci_za_poziciju].mean().round(2)

    primeri = (sub.sort_values("Min", ascending=False).groupby("Cluster")["Player"].apply(lambda s: ", ".join(s.head(3))))
    obrazlozenje["Examples"] = primeri
    return obrazlozenje