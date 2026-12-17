import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

from src.dohvati_podatke import kolone_po90

def uporedi_igrace(
        podaci: pd.DataFrame,
        igrac: str,
        broj_slicnih: int = 5,
        ista_pozicija: bool = True,
        metrika: str = "cosine"
    ) -> tuple[pd.Series, pd.DataFrame]:

    podaci_igraca = podaci[podaci["player"].str.contains(igrac, case=False, na=False)]
    if podaci_igraca.empty:
        raise ValueError(f"Nije pronađen igrač sa imenom '{igrac}'.")

    igrac_podaci = podaci_igraca.iloc[0]

    if ista_pozicija:
        igraci = podaci[podaci["position"] == igrac_podaci["position"]].copy().reset_index(drop=True)
    else:
        igraci = podaci.copy().reset_index(drop=True)

    igrac_indeks = igraci.index[igraci["player"] == igrac_podaci["player"]][0]

    skejler = StandardScaler()
    skalirano = skejler.fit_transform(igraci[kolone_po90])

    n_najblizi = min(broj_slicnih + 1, len(igraci))
    nn = NearestNeighbors(n_neighbors=n_najblizi, metric=metrika)
    nn.fit(skalirano)

    distance, indeksi = nn.kneighbors([skalirano[igrac_indeks]])

    rezultati = []
    for distanca, indeks in zip(distance[0], indeksi[0]):
        if indeks == igrac_indeks:
            continue

        kandidat = igraci.iloc[indeks]
        slicnost = (1.0 - distanca) * 100.0 if metrika == "cosine" else None 

        rezultati.append({
            "player": kandidat["player"],
            "team": kandidat["team"],
            "position": kandidat["position"],
            "minutes": int(kandidat["minutes"]),
            "distance": distanca,
            **({"similarity_%": round(slicnost, 1)} if slicnost is not None else {})
        })

    return igrac_podaci, pd.DataFrame(rezultati).sort_values(by="distance").reset_index(drop=True)
