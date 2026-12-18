import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from src.podaci import dohvati_podatke_za_poziciju


def uporedi_igrace(
    podaci: pd.DataFrame,
    igrac: str,
    broj_slicnih: int = 5,
    isti_arhetip: bool = True,
    metrika: str = "cosine",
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

        if metrika == "cosine":
            slicnost = max(0.0, min(100.0, (1.0 - float(distanca) / 2.0) * 100.0))
            rezultat["Slicnost"] = f"{slicnost:.2f}%"
        else:
            rezultat["Slicnost"] = round(float(distanca), 2)
   
    return igrac, pd.DataFrame(rezultat[:broj_slicnih])