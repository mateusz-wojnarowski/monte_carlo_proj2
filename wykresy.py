# WYKRESY DO RAPORTU - CAŁY PLIK NAPISANY PRZEZ CLAUDE
#
# Jedna funkcja = jeden wykres. Funkcja wczytuje CSV z folderu wyniki i oddaje fig.

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from main import wyplaty_n1, cena_dokladna_n1


# --- WSPÓLNY WYGLĄD: nazwy, kolory i znaczniki ustala się tylko tutaj ---

# klucz = nazwa metody w CSV, "nazwa" = napis w legendzie
slownik_metod = {
    "cmc":                    {"nazwa": "zwykłe MC",                    "kolor": "#3f3f3f", "znacznik": "o"},
    "antytetyczne":           {"nazwa": "zmienne antytetyczne",         "kolor": "#e2621b", "znacznik": "s"},
    "kontrolne":              {"nazwa": "zmienna kontrolna",            "kolor": "#2272d4", "znacznik": "D"},
    "stratyfikacja proporc.": {"nazwa": "stratyfikacja proporcjonalna", "kolor": "#00a886", "znacznik": "^"},
    "stratyfikacja optym.":   {"nazwa": "stratyfikacja optymalna",      "kolor": "#00663c", "znacznik": "v"},
}

# klucz = wartość C w CSV; odcienie fioletu, żeby nikt nie pomylił bariery z metodą
slownik_barier = {
    np.inf: {"nazwa": "bez bariery", "kolor": "#957fe8", "znacznik": "o"},
    150:    {"nazwa": "$C = 150$",   "kolor": "#6a4ce2", "znacznik": "s"},
    120:    {"nazwa": "$C = 120$",   "kolor": "#2f2070", "znacznik": "^"},
}

# linie pomocnicze (cena dokładna, poziom 1) zawsze wyglądają tak samo;
# zapis **linia_pomocnicza wkleja cały ten słownik jako argumenty funkcji
linia_pomocnicza = {"color": "black", "linestyle": "--", "linewidth": 1.2}

plt.rcParams.update({
    "figure.constrained_layout.use": True,  # żaden napis nie wystaje poza rysunek
    "font.family": "STIXGeneral",           # szeryfowa jak w raporcie, jest wbudowana w matplotlib
    "mathtext.fontset": "stix",             # ta sama czcionka dla N, n, m, C
    "font.size": 10,
    "axes.titlesize": 10,
    "lines.linewidth": 1.6,
    "lines.markersize": 6,
    "lines.markeredgecolor": "white",       # biała obwódka, żeby znaczniki się nie zlewały
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",                  # tylko poziome linie siatki
    "axes.axisbelow": True,                 # siatka pod wykresem, nie na nim
    "grid.color": "#e4e4e4",
    "legend.fontsize": 9,
    "legend.labelspacing": 0.35,
    "legend.framealpha": 1,                 # białe tło legendy, bez ramki
    "legend.edgecolor": "none",
})


def przecinek(x, pos=None):
    """Liczba po polsku, np. 0.01 -> 0,01. Argument pos dokłada matplotlib, tu jest zbędny."""
    return f"{x:g}".replace(".", ",")


SZEROKOSC = 6.3  # w calach, szerokość tekstu na stronie
warstwowe = ["stratyfikacja proporc.", "stratyfikacja optym."]


# --- WYKRESY ---
# plt.close(fig) na końcu każdej funkcji: bez tego Quarto pokazałoby wykres dwa razy

def os_n(ax):
    """Oś liczby sprawdzeń bariery n: logarytmiczna, podpisana tylko policzonymi wartościami."""
    sprawdzenia = [1, 2, 5, 10, 20, 50]
    ax.set_xscale("log")
    ax.set_xticks(sprawdzenia, labels=sprawdzenia)
    ax.minorticks_off()
    ax.set_xlabel("liczba sprawdzeń $n$")


def rys_wyplaty_w_warstwach():
    """Wypłata w każdej warstwie i liczba symulacji, jaką dostaje warstwa (n = 1)."""
    t = pd.read_csv("wyniki/tab_warstwy_n1.csv")
    fig, osie = plt.subplots(2, 3, figsize=(SZEROKOSC, 3.15), sharex=True, sharey="row",
                             height_ratios=[1.15, 1])
    for C, (gora, dol) in zip(slownik_barier, osie.T):
        _, D = wyplaty_n1(C, punkty=10**5)
        wybrane = t[t["C"] == C]
        m = len(wybrane)
        # szare tło: warstwy, w których wypłata jest zawsze równa 0
        for i in wybrane.loc[wybrane["odchylenie"] == 0, "warstwa"]:
            gora.axvspan(i - 0.5, i + 0.5, color="#ececec", linewidth=0)
            dol.axvspan(i - 0.5, i + 0.5, color="#ececec", linewidth=0)
        # każda warstwa ma tę samą szerokość, bo wszystkie są równie prawdopodobne
        gora.plot(np.linspace(0.5, m + 0.5, len(D)), D, color="#3f3f3f")
        gora.set_title(slownik_barier[C]["nazwa"])
        gora.set_ylim(-4, 130)
        dol.bar(wybrane["warstwa"], wybrane["liczba optym."] / 1000, width=0.8,
                color=slownik_metod["stratyfikacja optym."]["kolor"], label="alokacja optymalna")
        dol.axhline(wybrane["liczba proporc."].iloc[0] / 1000, color=slownik_metod["stratyfikacja proporc."]["kolor"],
                    label="alokacja proporcjonalna")
        dol.set_xticks(range(1, m + 1))
        dol.set_xlim(0.5, m + 0.5)
        dol.set_xlabel("warstwa $i$")
    osie[0, 0].set_ylabel("wypłata $D$")
    osie[1, 0].set_ylabel("symulacje $N_i$ (tys.)")
    fig.legend(*osie[1, 0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    plt.close(fig)
    return fig


def rys_liczba_warstw_panele():
    """Redukcja wariancji od liczby warstw m, osobno dla n = 1 i n = 50."""
    t = pd.read_csv("wyniki/tab_liczba_warstw_M20.csv")
    fig, osie = plt.subplots(1, 2, figsize=(SZEROKOSC, 2.35))
    for n, ax in zip([1, 50], osie):
        for metoda in reversed(warstwowe):
            styl = slownik_metod[metoda]
            wybrane = t[(t["metoda"] == metoda) & (t["n"] == n)]
            ax.plot(wybrane["m"], wybrane["redukcja"], color=styl["kolor"],
                    marker=styl["znacznik"], label=styl["nazwa"])
        ax.set_xscale("log")
        ax.set_xticks([2, 5, 10, 20, 50], labels=[2, 5, 10, 20, 50])
        ax.set_xlabel("liczba warstw $m$")
        ax.set_title(f"$n = {n}$")
        ax.axhline(1, label="zwykłe MC (poziom 1)", **linia_pomocnicza)
    osie[0].set_yscale("log")
    for ax in osie:
        ax.minorticks_off()
        ax.yaxis.set_major_formatter(przecinek)
    osie[1].set_ylim(0.86, 1.04)
    osie[0].set_ylabel("redukcja wariancji")
    fig.legend(*osie[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    plt.close(fig)
    return fig


def rys_cena():
    """Cena opcji od liczby sprawdzeń n, dla każdej bariery osobno, i odsetek przepadnięć."""
    t = pd.read_csv("wyniki/tab_porownanie_M20.csv")
    t = t[t["metoda"] == "antytetyczne"]
    fig, osie = plt.subplots(2, 2, figsize=(SZEROKOSC, 3.6), sharex=True)
    for C, ax in zip(slownik_barier, osie.flat):
        styl = slownik_barier[C]
        wybrane = t[t["C"] == C]
        # odchylenie standardowe średniej z M uruchomień to sqrt(wariancja / M)
        ax.errorbar(wybrane["n"], wybrane["cena"], yerr=1.96 * np.sqrt(wybrane["wariancja"] / wybrane["M"]),
                    color=styl["kolor"], marker=styl["znacznik"], capsize=3,
                    linestyle="none" if C == np.inf else "-")
        ax.set_title(styl["nazwa"])
        ax.set_ylabel("cena opcji")
        ax.yaxis.set_major_formatter(przecinek)
    dokladna = cena_dokladna_n1(np.inf)
    osie[0, 0].axhline(dokladna, label=f"cena dokładna: {przecinek(round(dokladna, 3))}", **linia_pomocnicza)
    osie[0, 0].set_ylim(16.15, 16.4)
    osie[0, 0].legend(loc="upper right")
    osie[0, 1].set_ylim(0, 8)
    osie[1, 0].set_ylim(0, 2)

    p = pd.read_csv("wyniki/tab_przepadanie.csv")
    for C in [120, 150]:
        styl = slownik_barier[C]
        wybrane = p[p["C"] == C]
        osie[1, 1].plot(wybrane["n"], wybrane["procent przepadlych"],
                        color=styl["kolor"], marker=styl["znacznik"], label=styl["nazwa"])
    osie[1, 1].set_title("jak często opcja przepada")
    osie[1, 1].set_ylabel("% symulacji")
    osie[1, 1].set_ylim(0, 60)
    osie[1, 1].legend(loc="center right", bbox_to_anchor=(1, 0.6))
    for ax in osie.flat:
        os_n(ax)
    for ax in osie[0]:
        ax.set_xlabel("")
    plt.close(fig)
    return fig


def rys_redukcja():
    """Redukcja wariancji wszystkich metod od n, osobno dla każdej bariery."""
    t = pd.read_csv("wyniki/tab_porownanie_M20.csv")
    fig, osie = plt.subplots(1, 3, figsize=(SZEROKOSC, 2.75), sharey=True)
    for C, ax in zip(slownik_barier, osie):
        dane = t[t["C"] == C]
        for metoda in ["antytetyczne", "kontrolne"]:
            styl = slownik_metod[metoda]
            wybrane = dane[dane["metoda"] == metoda]
            ax.plot(wybrane["n"], wybrane["redukcja"], color=styl["kolor"],
                    marker=styl["znacznik"], label=styl["nazwa"])
        for metoda in warstwowe:
            styl = slownik_metod[metoda]
            wybrane = dane[dane["metoda"] == metoda]
            # linia łączy tylko pierścienie, dlatego dla n = 1 bierze osobny wiersz tabeli
            pierscienie = pd.concat([dane[dane["metoda"] == metoda + " pierscienie"],
                                     wybrane[wybrane["n"] > 1]])
            ax.plot(pierscienie["n"], pierscienie["redukcja"], color=styl["kolor"],
                    marker=styl["znacznik"], label=styl["nazwa"])
            przedzialy = wybrane.loc[wybrane["n"] == 1, "redukcja"].item()
            ax.plot(1, przedzialy, color=styl["kolor"], marker=styl["znacznik"], markersize=9)
            ax.text(1.35, przedzialy, "przedziały", va="center", fontsize=9)
        ax.axhline(1, label="zwykłe MC (poziom 1)", **linia_pomocnicza)
        ax.set_title(slownik_barier[C]["nazwa"])
        os_n(ax)
        ax.set_yscale("log")
        ax.set_ylim(0.8, 50)
        ax.set_yticks([1, 2, 5, 10, 20, 50])
        ax.minorticks_off()
        ax.yaxis.set_major_formatter(przecinek)
    osie[0].set_ylabel("redukcja wariancji")
    fig.legend(*osie[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    plt.close(fig)
    return fig


# --- NIEUŻYWANE W RAPORCIE (stara wersja) ---
# korzystają z tabel, które są zakomentowane na końcu eksperymenty.py

# from main import ceny_akcji, S_0, r, sigma2
#
#
# def rys_przebiegi():
#     """Rys. 1: przykładowe przebiegi ceny akcji i bariera C = 150.
#
#     Kropka to pierwsze sprawdzenie, przy którym cena >= C (warto dopisać w podpisie).
#     """
#     C = 150
#     n = 50
#     ile = 8
#
#     # osobny generator, więc wykres nie zależy od losowań w eksperymentach;
#     # przy tym ziarnie do bariery dochodzą 2 przebiegi z 8, a średnio dochodzi ok. 21%
#     generator = np.random.default_rng(13)
#     Z = generator.normal(0, 1, (ile, n))
#     ceny = ceny_akcji(Z, S_0, r, sigma2)
#     ceny = np.column_stack([np.full(ile, S_0), ceny])  # na początku roku cena to S_0
#     czas = np.linspace(0, 1, n + 1)
#     doszly = np.max(ceny, axis=1) >= C  # maska: który przebieg doszedł do bariery
#
#     fig, ax = plt.subplots(figsize=(5.6, 3.6))
#     for przebieg in ceny[~doszly]:
#         linia = ax.plot(czas, przebieg, color="#8496a9", linewidth=1.1)[0]
#     linia.set_label("nie doszły do bariery")  # za pętlą, żeby w legendzie był jeden wpis, a nie sześć
#
#     for przebieg in ceny[doszly]:
#         pierwszy = np.argmax(przebieg >= C)  # numer pierwszego sprawdzenia z ceną >= C
#         linia = ax.plot(czas, przebieg, color="#c92f2f", marker="o", markevery=[pierwszy])[0]
#     linia.set_label("doszły do bariery")
#
#     ax.axhline(C, label=f"bariera $C = {C}$", **linia_pomocnicza)
#
#     ax.set_ylim(40, 205)  # u góry miejsce na legendę
#     ax.xaxis.set_major_formatter(przecinek)
#     ax.set_xlabel("czas (w latach)")
#     ax.set_ylabel("cena akcji")
#     ax.legend(loc="upper left")
#     plt.close(fig)
#     return fig
#
#
# def rys_zbieznosc():
#     """Rys. 2: wariancja estymatora od liczby symulacji N."""
#     t = pd.read_csv("wyniki/tab_zbieznosc.csv")
#
#     fig, ax = plt.subplots(figsize=(5.6, 3.6))
#     for metoda, styl in slownik_metod.items():
#         wybrane = t[t["metoda"] == metoda]
#         wariancja = wybrane["SE"] ** 2  # w CSV jest SE, czyli pierwiastek z wariancji
#         ax.plot(wybrane["N"], wariancja, color=styl["kolor"], marker=styl["znacznik"], label=styl["nazwa"])
#
#     # krótka linia o nachyleniu dokładnie -1, do porównania
#     N = np.array([1500, 15000])
#     ax.plot(N, 1.2 / N, **linia_pomocnicza)
#     ax.text(1500, 0.00003, "nachylenie $-1$")
#
#     ax.set_xscale("log")
#     ax.set_yscale("log")
#     ax.set_ylim(0.000008, 4)
#     ax.set_xlabel("liczba symulacji $N$")
#     ax.set_ylabel(r"wariancja estymatora $\mathrm{Var}(\hat{I}_N)$")
#     ax.legend(loc="upper right", borderaxespad=0)
#     plt.close(fig)
#     return fig
#
#
# def rys_liczba_warstw():
#     """Rys. 3: redukcja wariancji od liczby warstw m, dla n = 1 i n = 50."""
#     t = pd.read_csv("wyniki/tab_liczba_warstw.csv")
#
#     fig, ax = plt.subplots(figsize=(5.6, 3.6))
#     # n = 50: linie przerywane i małe znaczniki bez obwódki, bo obie prawie się pokrywają
#     for n, rodzaj_linii, rozmiar, obwodka in [(1, "-", 7, "white"), (50, "--", 4.5, "none")]:
#         for metoda in ["stratyfikacja optym.", "stratyfikacja proporc."]:
#             styl = slownik_metod[metoda]
#             wybrane = t[(t["metoda"] == metoda) & (t["n"] == n)]
#             ax.plot(wybrane["m"], wybrane["redukcja wzg cmc"],
#                     color=styl["kolor"], marker=styl["znacznik"], linestyle=rodzaj_linii,
#                     markersize=rozmiar, markeredgecolor=obwodka,
#                     label=f"{styl['nazwa']}, $n = {n}$")
#
#     ax.set_xscale("log")
#     ax.set_yscale("log")
#     warstwy = [2, 5, 10, 20, 50]
#     ax.set_xticks(warstwy, labels=warstwy)
#     ax.minorticks_off()
#     ax.set_ylim(0.6, 900)
#     ax.yaxis.set_major_formatter(przecinek)
#     ax.set_xlabel("liczba warstw $m$")
#     ax.set_ylabel("redukcja wariancji")
#     ax.legend(loc="upper left")
#     plt.close(fig)
#     return fig
#
#
# def rys_cena_od_n():
#     """Rys. 4: cena opcji od liczby sprawdzeń bariery n."""
#     t = pd.read_csv("wyniki/tab_cena_od_n.csv")
#
#     fig, ax = plt.subplots(figsize=(5.6, 3.6))
#     for C, styl in slownik_barier.items():
#         wybrane = t[t["C"] == C]
#         ax.plot(wybrane["n"], wybrane["cena"], color=styl["kolor"], marker=styl["znacznik"], label=styl["nazwa"])
#
#     dokladna = cena_dokladna_n1(np.inf)
#     ax.axhline(dokladna, label=f"cena dokładna bez bariery: {przecinek(dokladna)}", **linia_pomocnicza)
#
#     ax.set_xscale("log")
#     sprawdzenia = [1, 2, 5, 10, 20, 50]
#     ax.set_xticks(sprawdzenia, labels=sprawdzenia)
#     ax.minorticks_off()
#     ax.set_ylim(0, 18)
#     ax.set_xlabel("liczba sprawdzeń bariery w roku $n$")
#     ax.set_ylabel("cena opcji")
#     ax.legend(loc="upper right", bbox_to_anchor=(1, 0.86), borderaxespad=0)  # w pustym miejscu między liniami
#     plt.close(fig)
#     return fig
#
#
# def rys_redukcja_od_C():
#     """Rys. 5: redukcja wariancji od bariery C, dla n = 50."""
#     t = pd.read_csv("wyniki/tab_redukcja_od_C.csv")
#
#     fig, ax = plt.subplots(figsize=(5.6, 3.6))
#     for metoda in ["kontrolne", "antytetyczne"]:
#         styl = slownik_metod[metoda]
#         wybrane = t[t["metoda"] == metoda]
#         ax.plot(wybrane["C"], wybrane["redukcja wzg cmc"],
#                 color=styl["kolor"], marker=styl["znacznik"], label=styl["nazwa"])
#
#     # zwykłe MC porównane samo ze sobą daje zawsze 1
#     cmc = slownik_metod["cmc"]
#     ax.axhline(1, color=cmc["kolor"], linestyle="--", linewidth=1.2, label=f"{cmc['nazwa']} (poziom 1)")
#
#     ax.set_xticks([120, 150, 180, 200, 250, 300])
#     ax.set_yticks([1, 1.5, 2, 2.5, 3])
#     ax.yaxis.set_major_formatter(przecinek)
#     ax.set_xlabel("bariera $C$")
#     ax.set_ylabel("redukcja wariancji")
#     ax.legend(loc="upper left")
#     plt.close(fig)
#     return fig
