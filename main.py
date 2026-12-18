from src.arhetipovi import pronadji_arhetipove, odredi_klastere
from src.podaci import dohvati_podatke
from src.uporedjivanje import uporedi_igrace


def main():
    podaci = dohvati_podatke(min_minuti=450, putanja="podaci/igraci_podaci.csv")
    podaci = pronadji_arhetipove(podaci)

    for pozicija in ["DF", "MF", "FW"]:
        print(f"\n=== {pozicija} Arhetip Klasteri ===")
        print(odredi_klastere(podaci, pozicija).to_string())

    igrac = "Van Dijk"

    igrac, slicni_igraci = uporedi_igrace(podaci, igrac, broj_slicnih=5, isti_arhetip=True)
    print(f"\nNajbliži igrači {igrac['Player']}-u ({igrac['Squad']} | {igrac['Position']} | {igrac['Archetype']}):\n")
    print(slicni_igraci.to_string(index=False))


if __name__ == "__main__":
    main()