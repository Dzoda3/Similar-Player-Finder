from pathlib import Path
import pandas as pd
import kagglehub
import shutil

url = "hubertsidorowicz/football-players-stats-2024-2025"

stat_po_poziciji = {
    "DF": ["Tkl", "TklW", "Blocks", "Int", "Clr", "Recov", "PrgP", "PrgC", "Touches"],
    "MF": ["Gls", "Ast", "xG", "xA", "KP", "PrgP", "PrgC", "PPA", "Touches", "Carries", "Tkl", "Int", "Recov", "Blocks"],
    "FW": ["Gls", "Ast", "xG", "npxG", "xA", "KP", "PPA", "PrgC", "PrgR", "Touches", "Dis", "Tkl"]
}

proc_stat_po_poziciji = {
    "DF": ["Cmp%_stats_passing"],
    "MF": ["Cmp%_stats_passing"],
    "FW": ["Cmp%_stats_passing"]
}

def dohvati_podatke(liga_filter: str = None, min_minuti: int = 450, putanja: str = "podaci/igraci_podaci.csv") -> pd.DataFrame:
    if not Path(putanja).exists():
        kagglehub.dataset_download("hubertsidorowicz/football-players-stats-2024-2025", output_dir="podaci")
        Path("podaci/players_data-2024_2025.csv").rename(putanja)
        Path("podaci/players_data_light-2024_2025.csv").unlink(missing_ok=True)
        shutil.rmtree(Path("podaci/.complete"))

    podaci = pd.read_csv(putanja)
    podaci["Pozicija"] = podaci["Pos"].astype(str).str.split(",").str[0].str.strip()
    
    podaci["Min"] = pd.to_numeric(podaci["Min"], errors="coerce").fillna(0)
    podaci["90s"] = pd.to_numeric(podaci["90s"], errors="coerce").fillna(0)
    podaci = podaci[(podaci["Min"] >= min_minuti) & (podaci["90s"] > 0)].copy()

    if liga_filter:
        podaci = podaci[podaci["Comp"].str.contains(liga_filter, case=False, na=False)].copy()

    stat_kolone = sorted({k for kolone in stat_po_poziciji.values() for k in kolone})
    proc_stat_kolone = sorted({k for kolone in proc_stat_po_poziciji.values() for k in kolone})

    for kolona in stat_kolone:
        if kolona not in podaci.columns:
            print(f"Nedostaje kolona '{kolona}' u podacima")
            continue
        podaci[kolona] = pd.to_numeric(podaci[kolona], errors="coerce").fillna(0.0)
        podaci[f"{kolona}_po90"] = podaci[kolona] / podaci["90s"]

    for kolona in proc_stat_kolone:
        if kolona not in podaci.columns:
            print(f"Nedostaje kolona '{kolona}' u podacima")
            continue
        podaci[kolona] = pd.to_numeric(podaci[kolona], errors="coerce").fillna(0.0)

    podaci.to_csv("podaci/obradjeni_podaci.csv", index=False)

    return podaci