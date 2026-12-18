import io
import requests

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.podaci import dohvati_podatke, dohvati_podatke_za_poziciju
from src.arhetipovi import odredi_klastere, pronadji_arhetipove
from src.uporedjivanje import uporedi_igrace
from urllib.parse import quote
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Similar Player Finder", page_icon="⚽", layout="wide")


@st.cache_data(show_spinner="Učitavam podatke i računam arhetipove...")
def ucitaj_i_klasteruj(min_minuti: int) -> pd.DataFrame:
    df = dohvati_podatke(min_minuti=min_minuti, putanja="podaci/igraci_podaci.csv")
    return pronadji_arhetipove(df)


def nacrtaj_radar(
    df: pd.DataFrame,
    igrac_a: pd.Series,
    igrac_b: pd.Series,
    kolone: list[str],
) -> io.BytesIO:
    poz_df = df[df["Position"] == igrac_a["Position"]]
    pct_a = [float((poz_df[c] <= igrac_a[c]).mean() * 100) for c in kolone]
    pct_b = [float((poz_df[c] <= igrac_b[c]).mean() * 100) for c in kolone]

    labele = [
        c.replace("_per90", "/90").replace("Pass_completion_rate", "Cmp%").replace("_pct", "%")
        for c in kolone
    ]
    n = len(kolone)
    uglovi = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()

    pct_a += pct_a[:1]
    pct_b += pct_b[:1]
    uglovi += uglovi[:1]

    fig, ax = plt.subplots(figsize=(4.8, 4.8), subplot_kw={"polar": True})
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")

    ax.plot(uglovi, pct_a, color="#3b82f6", linewidth=2, label=f"{igrac_a['Player']} ({igrac_a['Squad']})")
    ax.fill(uglovi, pct_a, color="#3b82f6", alpha=0.25)

    ax.plot(uglovi, pct_b, color="#f97316", linewidth=2, label=f"{igrac_b['Player']} ({igrac_b['Squad']})")
    ax.fill(uglovi, pct_b, color="#f97316", alpha=0.25)

    ax.set_xticks(uglovi[:-1])
    ax.set_xticklabels(labele, fontsize=8, color="#cbd5e1")
    ax.set_ylim(0, 100)
    ax.set_yticks([25, 50, 75, 100])
    ax.set_yticklabels(["25", "50", "75", "100"], fontsize=6.5, color="#94a3b8")

    ax.grid(color="#94a3b8", alpha=0.28, linewidth=0.8)
    ax.spines["polar"].set_color("#94a3b8")
    ax.spines["polar"].set_alpha(0.4)

    ax.set_title("Percentile poređenja", pad=28, fontsize=10, fontweight="bold", color="#e2e8f0")
    legend = ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False, fontsize=8)
    for text in legend.get_texts():
        text.set_color("#e2e8f0")

    fig.subplots_adjust(top=0.82, bottom=0.14)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", transparent=True, dpi=200, bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)
    buf.seek(0)
    return buf

@st.cache_data(ttl=86400, show_spinner=False)
def dohvati_sliku_igraca(ime: str) -> str | None:
    headers = {"User-Agent": "SimilarPlayerFinder/1.0 (streamlit app)"}
    kandidati = [ime, f"{ime} (footballer)"]

    for naslov in kandidati:
        try:
            url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{quote(naslov.replace(' ', '_'))}"
            r = requests.get(url, headers=headers, timeout=4)
            if r.status_code != 200:
                continue
            data = r.json()
            opis = (data.get("description") or "").lower()
            # Preskoči disambiguation stranice i pogrešne osobe koje nisu fudbaleri
            if data.get("type") == "disambiguation":
                continue
            if naslov == ime and not any(k in opis for k in ["footballer", "soccer", "goalkeeper", "midfielder", "forward", "defender"]):
                continue
            thumb = data.get("thumbnail", {}).get("source")
            if thumb:
                return thumb
        except Exception:
            continue
    return None

PODRAZUMEVANE_OSE = {
    "DF": ("PrgP_per90", "Clr_per90"),
    "MF": ("PrgP_per90", "Tkl_per90"),
    "FW": ("xG_per90", "xA_per90"),
}


def _lep_naziv_kolone(kolona: str) -> str:
    return (
        kolona.replace("_per90", " / 90")
        .replace("Pass_completion_rate", "Pass Completion %")
        .replace("_pct", " %")
    )


def nacrtaj_2stat_graf(
    df: pd.DataFrame,
    pozicija: str,
    x_kol: str,
    y_kol: str,
    boji_po: str = "Archetype",
    liga_filter: str = "Sve lige",
    istakni_igraca: str | None = None,
) -> io.BytesIO:
    sub = df[(df["Position"] == pozicija) & (df["Cluster"] >= 0)].copy()
    if liga_filter != "Sve lige":
        sub = sub[sub["Comp"] == liga_filter].copy()

    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")

    paleta = ["#3b82f6", "#f97316", "#22c55e", "#e879f9", "#eab308", "#06b6d4", "#f43f5e"]
    grupe = sorted(sub[boji_po].dropna().unique().tolist())

    for i, grupa in enumerate(grupe):
        g = sub[sub[boji_po] == grupa]
        ax.scatter(
            g[x_kol],
            g[y_kol],
            s=44,
            alpha=0.78,
            color=paleta[i % len(paleta)],
            edgecolors="none",
            label=grupa,
        )

    # Prosečne linije za brzu orijentaciju (kvadranti)
    ax.axvline(sub[x_kol].mean(), color="#94a3b8", linestyle="--", linewidth=0.9, alpha=0.45)
    ax.axhline(sub[y_kol].mean(), color="#94a3b8", linestyle="--", linewidth=0.9, alpha=0.45)

    # Označi po 2 vodeća igrača po izabranim statistikama (zbirno)
    if not sub.empty:
        sub["_rang"] = sub[x_kol].rank(pct=True) + sub[y_kol].rank(pct=True)
        za_oznake = sub.sort_values("_rang", ascending=False).groupby(boji_po).head(2)
        for r in za_oznake.itertuples():
            ax.annotate(
                r.Player.split()[-1],
                (getattr(r, x_kol), getattr(r, y_kol)),
                xytext=(5, 4),
                textcoords="offset points",
                fontsize=7.5,
                color="#e2e8f0",
                alpha=0.92,
            )

    # Istakni izabranog igrača ako je odabran
    if istakni_igraca:
        target = sub[sub["Player"] == istakni_igraca]
        if not target.empty:
            t = target.iloc[0]
            ax.scatter(
                [t[x_kol]],
                [t[y_kol]],
                s=195,
                facecolors="none",
                edgecolors="#facc15",
                linewidths=2.4,
                zorder=5,
            )
            ax.annotate(
                t["Player"],
                (t[x_kol], t[y_kol]),
                xytext=(8, 8),
                textcoords="offset points",
                fontsize=9,
                fontweight="bold",
                color="#facc15",
            )

    ax.set_xlabel(_lep_naziv_kolone(x_kol), fontsize=9.5, color="#cbd5e1", labelpad=8)
    ax.set_ylabel(_lep_naziv_kolone(y_kol), fontsize=9.5, color="#cbd5e1", labelpad=8)
    ax.set_title(
        f"{_lep_naziv_kolone(y_kol)} vs {_lep_naziv_kolone(x_kol)} — {pozicija} ({liga_filter})",
        fontsize=11,
        fontweight="bold",
        color="#e2e8f0",
        pad=14,
    )
    ax.tick_params(colors="#94a3b8", labelsize=8)
    ax.grid(color="#94a3b8", alpha=0.18, linewidth=0.7)
    for spine in ax.spines.values():
        spine.set_color("#94a3b8")
        spine.set_alpha(0.35)

    legend = ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=8.5)
    for text in legend.get_texts():
        text.set_color("#e2e8f0")

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", transparent=True, dpi=200, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    buf.seek(0)
    return buf


def nacrtaj_liga_arhetip_bar(df: pd.DataFrame, pozicija: str) -> io.BytesIO:
    sub = df[(df["Position"] == pozicija) & (df["Cluster"] >= 0)]
    tabela = pd.crosstab(sub["Comp"], sub["Archetype"])

    fig, ax = plt.subplots(figsize=(8.8, 4.0))
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")

    paleta = ["#3b82f6", "#f97316", "#22c55e", "#e879f9", "#eab308"]
    tabela.plot(kind="bar", stacked=True, ax=ax, color=paleta[: len(tabela.columns)], edgecolor="none", width=0.68)

    ax.set_title(f"Broj igrača po arhetipu i ligi ({pozicija})", fontsize=11, fontweight="bold", color="#e2e8f0", pad=12)
    ax.set_xlabel("")
    ax.set_ylabel("Broj igrača", fontsize=9, color="#cbd5e1")
    ax.tick_params(axis="x", rotation=15, colors="#cbd5e1", labelsize=8.5)
    ax.tick_params(axis="y", colors="#94a3b8", labelsize=8)
    ax.grid(axis="y", color="#94a3b8", alpha=0.2, linewidth=0.7)
    for spine in ax.spines.values():
        spine.set_color("#94a3b8")
        spine.set_alpha(0.35)

    legend = ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=8.5)
    for text in legend.get_texts():
        text.set_color("#e2e8f0")

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", transparent=True, dpi=200, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    buf.seek(0)
    return buf

def prikazi_profil_karticu(igrac_red: pd.Series):
    arhetip = igrac_red["Archetype"] or "—"
    liga = igrac_red["Comp"]
    godine = int(igrac_red["Age"]) if pd.notna(igrac_red["Age"]) else "—"
    slika_url = dohvati_sliku_igraca(igrac_red["Player"])

    if slika_url:
        desna_strana = (
            f'<img src="{slika_url}" alt="{igrac_red["Player"]}" '
            f'style="width: 150px; height: 150px; object-fit: cover; object-position: top; '
            f'border-radius: 10px; border: 1px solid rgba(148, 163, 184, 0.3);" />'
        )
    else:
        inicijali = "".join(deo[0] for deo in str(igrac_red["Player"]).split()[:2]).upper()
        desna_strana = (
            f'<div style="width: 150px; height: 150px; border-radius: 10px; '
            f'background: rgba(59, 130, 246, 0.18); border: 1px solid rgba(148, 163, 184, 0.3); '
            f'display: flex; align-items: center; justify-content: center; '
            f'font-size: 2rem; font-weight: 700; color: #cbd5e1;">{inicijali}</div>'
        )

    st.markdown(
        f"""
        <div style="
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1.25rem;
            padding: 1.15rem 1.4rem;
            border-radius: 12px;
            border: 1px solid rgba(148, 163, 184, 0.25);
            background: rgba(148, 163, 184, 0.06);
            margin-bottom: 1.1rem;
        ">
            <div>
                <div style="font-size: 1.55rem; font-weight: 700; line-height: 1.2; margin-bottom: 0.65rem;">
                    {igrac_red['Player']}
                </div>
                <div style="display: flex; flex-direction: column; gap: 0.25rem; font-size: 0.96rem; opacity: 0.93;">
                    <span><b>Godine:</b> {godine}</span>
                    <span><b>Tim:</b> {igrac_red['Squad']}</span>
                    <span><b>Liga:</b> {liga}</span>
                    <span><b>Pozicija:</b> {igrac_red['Position']}</span>
                    <span><b>Arhetip:</b> {arhetip}</span>
                </div>
            </div>
            <div style="flex-shrink: 0; margin-right: 2rem;">
                {desna_strana}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


st.title("Pretraga sličnih fudbalskih igrača")

# --- Sidebar filteri ---
with st.sidebar:
    st.header("Podešavanja")
    min_minuti = st.slider("Minimalno minuta", min_value=270, max_value=2500, value=900, step=90)
    podaci = ucitaj_i_klasteruj(min_minuti)

    dostupne_pozicije = [p for p in ["DF", "MF", "FW"] if p in podaci["Position"].unique()]
    poz_filter = st.multiselect("Filter pozicija (opciono)", dostupne_pozicije, default=[])
    
    lige = sorted(podaci["Comp"].dropna().unique().tolist())
    izabrana_liga = st.selectbox("Filter lige rezultata", ["Sve lige"] + lige)

    broj_slicnih = st.slider("Broj sličnih igrača", min_value=3, max_value=15, value=5)
    isti_arhetip = st.toggle("Samo isti arhetip", value=True)
    metrika = st.selectbox("Metrika sličnosti", ["euclidean", "cosine"])

filtrirani = podaci[podaci["Position"].isin(poz_filter)] if poz_filter else podaci
if filtrirani.empty:
    st.warning("Nema igrača za izabrane filtere.")
    st.stop()

# --- Tabovi ---
tab_pretraga, tab_arhetipovi, tab_klasteri = st.tabs(
    ["Pretraga sličnih igrača", "Pregled arhetipova", "Mapa klastera"]
)

with tab_pretraga:
    opcije = (
        filtrirani.sort_values("Min", ascending=False)[["Player", "Squad", "Position"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    oznake = [f"{r.Player} — {r.Squad} ({r.Position})" for r in opcije.itertuples()]
    izbor = st.selectbox("Izaberi igrača", oznake)
    izabrani_igrac_ime = opcije.iloc[oznake.index(izbor)]["Player"]

    baza_za_poredjenje = podaci.copy()
    if izabrana_liga != "Sve lige":
        target_red = podaci[podaci["Player"] == izabrani_igrac_ime]
        baza_za_poredjenje = pd.concat(
            [podaci[podaci["Comp"] == izabrana_liga], target_red],
            ignore_index=True,
        ).drop_duplicates(subset=["Player", "Squad"])

    try:
        igrac_red, slicni_df = uporedi_igrace(
            baza_za_poredjenje,
            izabrani_igrac_ime,
            broj_slicnih=broj_slicnih,
            isti_arhetip=isti_arhetip,
            metrika=metrika,
        )
    except ValueError as e:
        st.error(str(e))
        st.stop()

    prikazi_profil_karticu(igrac_red)

    st.subheader(f"Top {len(slicni_df)} najsličnijih igrača")
    st.dataframe(slicni_df, use_container_width=True, hide_index=True)

    if not slicni_df.empty:
        prikazi_radar = st.toggle("📈 Prikaži radar poređenje", value=False)
        if prikazi_radar:
            slicna_imena = [ime for ime in slicni_df["Igrac"].tolist() if ime != igrac_red["Player"]]
            poredi_sa = st.selectbox("Uporedi sa igračem", slicna_imena)
            drugi_red = (
                baza_za_poredjenje[baza_za_poredjenje["Player"] == poredi_sa]
                .sort_values("Min", ascending=False)
                .iloc[0]
            )
            kolone = dohvati_podatke_za_poziciju(igrac_red["Position"])
            buf = nacrtaj_radar(podaci, igrac_red, drugi_red, kolone)
            _, col_centar, _ = st.columns([1, 2, 1])
            with col_centar:
                st.image(buf, width=460)

with tab_arhetipovi:
    izabrana_poz = st.selectbox("Izaberi poziciju", dostupne_pozicije)
    tabela = odredi_klastere(podaci, izabrana_poz)
    st.dataframe(tabela, use_container_width=True)

with tab_klasteri:
    c1, c2, c3 = st.columns(3)
    with c1:
        k_poz = st.selectbox("Pozicija", dostupne_pozicije, key="mapa_poz")
    with c2:
        k_liga = st.selectbox("Liga", ["Sve lige"] + lige, key="mapa_liga")
    with c3:
        boji_izbor = st.radio("Oboji tačke po", ["Arhetip", "Liga"], horizontal=True, key="mapa_boja")

    kolone_poz = dohvati_podatke_za_poziciju(k_poz)
    def_x, def_y = PODRAZUMEVANE_OSE.get(k_poz, (kolone_poz[0], kolone_poz[1]))
    idx_x = kolone_poz.index(def_x) if def_x in kolone_poz else 0
    idx_y = kolone_poz.index(def_y) if def_y in kolone_poz else min(1, len(kolone_poz) - 1)

    sx, sy, si = st.columns(3)
    with sx:
        x_kol = st.selectbox("X osa", kolone_poz, index=idx_x, format_func=_lep_naziv_kolone, key=f"x_{k_poz}")
    with sy:
        y_kol = st.selectbox("Y osa", kolone_poz, index=idx_y, format_func=_lep_naziv_kolone, key=f"y_{k_poz}")
    with si:
        opcije_igraci = podaci[podaci["Position"] == k_poz]
        if k_liga != "Sve lige":
            opcije_igraci = opcije_igraci[opcije_igraci["Comp"] == k_liga]
        imena_za_isticanje = ["—"] + sorted(opcije_igraci["Player"].dropna().unique().tolist())
        istakni = st.selectbox("Istakni igrača (opciono)", imena_za_isticanje, key="mapa_istakni")

    boji_kolona = "Archetype" if boji_izbor == "Arhetip" else "Comp"

    graf_buf = nacrtaj_2stat_graf(
        podaci,
        pozicija=k_poz,
        x_kol=x_kol,
        y_kol=y_kol,
        boji_po=boji_kolona,
        liga_filter=k_liga,
        istakni_igraca=None if istakni == "—" else istakni,
    )
    st.image(graf_buf, width="stretch")

    st.divider()
    bar_buf = nacrtaj_liga_arhetip_bar(podaci, pozicija=k_poz)
    st.image(bar_buf, width="stretch")