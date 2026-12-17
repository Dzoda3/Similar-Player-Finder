from dohvati_podatke import dohvati_podatke
from pathlib import Path
import pandas as pd

putanja = "podaci/obradjeni_podaci.csv"

def main():
    if Path(putanja).exists():
        podaci = pd.read_csv(putanja)
    else:
        podaci = dohvati_podatke(min_minuti=450, putanja=putanja)

if __name__ == "__main__":
    main()