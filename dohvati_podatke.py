from pathlib import Path
import pandas as pd
import requests

url = "https://fantasy.premierleague.com/api/bootstrap-static/"

kolone = [
    "goals_scored",
    "assists",
    "expected_goals",
    "expected_assists",
    "influence",
    "creativity",
    "threat",
]

kolone_po90 = [f"{kolona}_per90" for kolona in kolone]

def dohvati_podatke(min_minuti: int = 450, putanja: str = "podaci/obradjeni_podaci.csv") -> pd.DataFrame:
    odgovor = requests.get(url)
    odgovor.raise_for_status()  
    podaci = odgovor.json()

    igraci = pd.DataFrame(podaci['elements'])
    timovi = {t["id"]: t["name"] for t in podaci['teams']}
    pozicije = {p["id"]: p["singular_name_short"] for p in podaci['element_types']}

    igraci["team_name"] = igraci["team"].map(timovi)
    igraci["position"] = igraci["element_type"].map(pozicije)
    igraci["player_name"] = igraci["first_name"] + " " + igraci["second_name"]

    for kolona in kolone:
        igraci[kolona] = pd.to_numeric(igraci[kolona], errors='coerce').fillna(0.0)

    obradjeni_podaci = igraci[(igraci["position"] != "GKP") & (igraci["minutes"] >= min_minuti)].copy()
    
    for kolona in kolone:
        obradjeni_podaci[f"{kolona}_per90"] = (obradjeni_podaci[kolona] / obradjeni_podaci["minutes"]) * 90.0

    korisne_kolone = ["player_name", "team_name", "position", "minutes"] + kolone_po90
    obradjeni_podaci = obradjeni_podaci[korisne_kolone].reset_index(drop=True)

    izlaz = Path(putanja)
    izlaz.parent.mkdir(parents=True, exist_ok=True)
    obradjeni_podaci.to_csv(izlaz, index=False)

    return obradjeni_podaci