import pandas as pd
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

import podaci
from src.podaci import dohvati_podatke_za_poziciju
from src.podaci import TEZINE_PO_POZICIJI
from src.arhetipovi import tezine_za_arhetipove

def uporedi_igrace(
    podaci: pd.DataFrame,
    igrac: str,
    broj_slicnih: int = 5,
    isti_arhetip: bool = True,
    metrika: str = "euclidean",
) -> tuple[pd.Series, pd.DataFrame]:
    igraci = podaci[podaci["Player"].str.contains(igrac, case=False, na=False)]
    if igraci.empty:
        raise ValueError(f"Ne postoji igrac '{igrac}'")

    igrac = igraci.sort_values("Min", ascending=False).iloc[0]
    pozicija = igrac["Position"]
    podaci_za_poziciju = dohvati_podatke_za_poziciju(pozicija)

    svi_igraci = podaci[podaci["Position"] == pozicija].copy().reset_index(drop=True)
    scaler = StandardScaler()
    skalirano = scaler.fit_transform(svi_igraci[podaci_za_poziciju])
    skalirano = np.clip(skalirano, -3.0, 3.0)
    
    if isti_arhetip and igrac["Cluster"] >= 0:
        tezine_vektor = tezine_za_arhetipove(pozicija, igrac["Archetype"], podaci_za_poziciju)
    else:
        tezine = TEZINE_PO_POZICIJI.get(pozicija, {})
        tezine_vektor = np.array([tezine.get(p, 1.0) for p in podaci_za_poziciju])
    
    skalirano = skalirano * tezine_vektor

    if isti_arhetip:
        maska = svi_igraci["Cluster"] == igrac["Cluster"]
    else:
        maska = pd.Series(True, index=svi_igraci.index)

    slicni_igraci = svi_igraci[maska].copy().reset_index(drop=True)
    slicni_igraci_skalirani = skalirano[maska.values]

    igrac_indeks = slicni_igraci.index[(slicni_igraci["Player"] == igrac["Player"]) & (slicni_igraci["Squad"] == igrac["Squad"])][0]

    n_neighbors = min(broj_slicnih + 1, len(slicni_igraci))
    nn = NearestNeighbors(n_neighbors=n_neighbors, metric=metrika)
    nn.fit(slicni_igraci_skalirani)

    distance, indeksi = nn.kneighbors([slicni_igraci_skalirani[igrac_indeks]])

    if metrika == "euclidean":
        sve_dist = np.linalg.norm(slicni_igraci_skalirani - slicni_igraci_skalirani[igrac_indeks], axis=1,)
        skala_dist = max(float(np.percentile(sve_dist, 95)), 1e-9)

    rezultat = []
    for distanca, indeks in zip(distance[0], indeksi[0]):
        if indeks == igrac_indeks:
            continue

        slican_igrac = slicni_igraci.iloc[indeks]
        rezultat.append({
            "Igrac": slican_igrac["Player"],
            "Tim": slican_igrac["Squad"],
            "Liga": slican_igrac["Comp"],
            "Godine": slican_igrac["Age"],
            "Arhetip": slican_igrac["Archetype"],
        })

        if metrika == "euclidean":
            slicnost = max(0.0, min(100.0, (1.0 - float(distanca) / skala_dist) * 100.0))
            rezultat[-1]["Slicnost"] = f"{slicnost:.2f}%"
        elif metrika == "cosine":
            slicnost = max(0.0, min(100.0, (1.0 - float(distanca)) * 100.0))
            rezultat[-1]["Slicnost"] = f"{slicnost:.2f}%"
        else:
            rezultat[-1]["Distanca"] = round(float(distanca), 3)

    return igrac, pd.DataFrame(rezultat[:broj_slicnih])