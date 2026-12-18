from pathlib import Path
import pandas as pd
import kagglehub
import shutil

URL = "hubertsidorowicz/football-players-stats-2024-2025"

STAT_PO_POZICIJI = {
    "DF": ["Tkl", "TklW", "Blocks", "Int", "Clr", "Recov", "PrgP", "PrgC", "Touches"],
    "MF": ["Gls", "Ast", "xG", "xA", "KP", "PrgP", "PrgC", "PPA", "Touches", "Carries", "Tkl", "Int", "Recov", "Blocks"],
    "FW": ["Gls", "Ast", "xG", "npxG", "xA", "KP", "PPA", "PrgC", "PrgR", "Touches", "Dis", "Tkl"]
}

PROC_STAT_PO_POZICIJI = {
    "DF": ["Cmp%"],
    "MF": ["Cmp%"],
    "FW": ["Cmp%"]
}

TEZINE_PO_POZICIJI = {
    "DF": {"Tkl_per90": 1.2, "TklW_per90": 1.0, "Int_per90": 1.2, "Clr_per90": 1.3, "Blocks_per90": 1.0, "Recov_per90": 0.8, "PrgP_per90": 1.4, "PrgC_per90": 1.3, "Touches_per90": 1.0, "Pass_completion_rate": 1.2},
    "MF": {"Gls_per90": 1.0, "Ast_per90": 0.9, "xG_per90": 1.1, "xA_per90": 1.2, "KP_per90": 1.2, "PrgP_per90": 1.5, "PrgC_per90": 1.2, "PPA_per90": 1.0, "Touches_per90": 0.9, "Carries_per90": 0.9, "Tkl_per90": 1.3, "Int_per90": 1.2, "Recov_per90": 1.0, "Blocks_per90": 0.8, "Pass_completion_rate": 1.1},
    "FW": {"Gls_per90": 1.5, "xG_per90": 1.6, "npxG_per90": 1.5, "Ast_per90": 1.0, "xA_per90": 1.3, "KP_per90": 1.2, "PPA_per90": 1.1, "PrgC_per90": 1.3, "PrgR_per90": 1.2, "Touches_per90": 0.7, "Pass_completion_rate": 0.6, "Dis_per90": 0.4, "Tkl_per90": 0.3}
}

def dohvati_podatke_za_poziciju(pozicija: str,) -> list[str]:
    return [f"{kolona}_per90" for kolona in STAT_PO_POZICIJI[pozicija]] + ["Pass_completion_rate"]

def dohvati_podatke(liga_filter: str = None, min_minuti: int = 900, putanja: str = "podaci/igraci_podaci.csv") -> pd.DataFrame:
    if not Path(putanja).exists():
        kagglehub.dataset_download("hubertsidorowicz/football-players-stats-2024-2025", output_dir="podaci")
        Path("podaci/players_data-2024_2025.csv").rename(putanja)
        Path("podaci/players_data_light-2024_2025.csv").unlink(missing_ok=True)
        shutil.rmtree(Path("podaci/.complete"))

    podaci = pd.read_csv(putanja)
    podaci["Comp"] = podaci["Comp"].astype(str).str.split(" ", n=1).str[-1].str.strip()
    
    podaci["Position"] = podaci["Pos"].astype(str).str.split(",").str[0].str.strip()
    podaci = podaci[podaci["Position"].isin(["DF", "MF", "FW"])].copy()

    podaci["Min"] = pd.to_numeric(podaci["Min"], errors="coerce").fillna(0)
    podaci["90s"] = pd.to_numeric(podaci["90s"], errors="coerce").fillna(0)
    podaci = podaci[(podaci["Min"] >= min_minuti) & (podaci["90s"] > 0)].copy()

    if liga_filter is not None:
        podaci = podaci[podaci["Comp"].str.contains(liga_filter, case=False, na=False)].copy()

    stat_kolone = sorted({k for kolone in STAT_PO_POZICIJI.values() for k in kolone})
    proc_stat_kolone = sorted({k for kolone in PROC_STAT_PO_POZICIJI.values() for k in kolone})

    for kolona in stat_kolone:
        if kolona not in podaci.columns:
            print(f"Nedostaje kolona '{kolona}' u podacima")
            continue
        podaci[kolona] = pd.to_numeric(podaci[kolona], errors="coerce").fillna(0.0)
        podaci[f"{kolona}_per90"] = podaci[kolona] / podaci["90s"]

    for kolona in proc_stat_kolone:
        if kolona not in podaci.columns:
            print(f"Nedostaje kolona '{kolona}' u podacima")
            continue
        podaci["Pass_completion_rate"] = pd.to_numeric(podaci[kolona], errors="coerce").fillna(0.0)

    podaci.to_csv("podaci/obradjeni_podaci.csv", index=False)

    return podaci