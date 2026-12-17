from pathlib import Path
import pandas as pd

from src.dohvati_podatke import dohvati_podatke
from src.uporedi_igrace import uporedi_igrace

putanja = "podaci/obradjeni_podaci.csv"

def main():
    if Path(putanja).exists():
        podaci = pd.read_csv(putanja)
    else:
        podaci = dohvati_podatke(min_minuti=450, putanja=putanja)


    igrac = "Jacquet"
    igrac_podaci, slicni_igraci = uporedi_igrace(podaci, igrac, broj_slicnih=5, ista_pozicija=True, metrika="cosine")

    print(f"Najslicniji igraci igracu {igrac_podaci['player']} ({igrac_podaci['team']}, {igrac_podaci['position']}):")
    print(slicni_igraci.to_string(index=False))

if __name__ == "__main__":
    main()