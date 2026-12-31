#liczy wszystkie tabele do raportu i zapisuje je w folderze wyniki
import os
from functools import partial
import numpy as np
import pandas as pd
from main import (symulacja_cmc_bariera, symulacja_antytetyczna, symulacja_kontrolne,
                  symulacja_warstwowa_prop, symulacja_warstwowa_opt,
                  zbierz_symulacje, pokrycie, ceny_akcji, cena_dokladna_n1, wyplaty_n1,
                  S_0, r, sigma2)

#niektore tabele nieuzwane sa w komentarzach
#funkcje liczace tabele

def zapisz(tabela, nazwa):
    tabela.to_csv(f"wyniki/{nazwa}.csv", index=False)
    print(nazwa)
    print(tabela.to_string())


#licz tabela M i tabelke pokrycia:claude
def licz_tabele_M(przypadki, N, n, C, M):
    """Cena, wariancja estymatora i redukcja wariancji dla kazdego przypadku, z M uruchomien.

    przypadki to lista par (opis, funkcja), pierwsza para to cmc, bo do niego porownujemy.
    Niepewnosc redukcji to jej odchylenie standardowe.
    """
    tabela = []
    for numer, (opis, funkcja) in enumerate(przypadki):
        ceny, SE = zbierz_symulacje(funkcja, N, n, C, M)
        wariancje = SE**2
        wariancja = np.mean(wariancje)
        blad = np.std(wariancje, ddof=1) / np.sqrt(M) / wariancja #wzgledny blad sredniej wariancji
        if numer == 0:
            wariancja_cmc, blad_cmc = wariancja, blad
        redukcja = wariancja_cmc / wariancja
        niepewnosc = redukcja * np.sqrt(blad**2 + blad_cmc**2) if numer > 0 else 0
        tabela.append({**opis, "N": N, "M": M, "n": n, "C": C, "cena": np.mean(ceny), "wariancja": wariancja,
                       "redukcja": redukcja, "niepewnosc": niepewnosc})
    return tabela

def licz_tabele_pokrycia(slownik_metod, N, n, C, M):
    tabela = []
    for nazwa, funkcja in slownik_metod.items():
        ceny, bledy = zbierz_symulacje(funkcja, N, n, C, M)
        tabela.append({"metoda": nazwa, "srednia cen": np.mean(ceny),
                       "odchylenie cen": np.std(ceny, ddof=1),
                       "srednie SE": np.mean(bledy),
                       "pokrycie": pokrycie(ceny, bledy, cena_dokladna_n1(C))})
    return pd.DataFrame(tabela)
def licz_tabele_bariery(N, lista_n, lista_C):
    tabela = []
    for n in lista_n:
        Z = np.random.normal(0, 1, (N, n))
        najwyzsza = np.max(ceny_akcji(Z, S_0, r, sigma2), axis=1)
        for C in lista_C:
            tabela.append({"n": n, "C": C,
                           "procent przepadlych": 100 * np.mean(najwyzsza >= C)})
    return pd.DataFrame(tabela)

#claude
def licz_tabele_teorii(lista_C, m, czesc_pilotazu):
    """Redukcje dla n = 1 obliczone ze wzorow na wariancje i wielkosci, od ktorych zaleza."""
    tabela = []
    for C in lista_C:
        Z, D = wyplaty_n1(C)
        wariancja = np.var(D)
        rho = np.corrcoef(D, Z)[0, 1]
        kowariancja = np.mean(D * D[::-1]) - np.mean(D)**2 #D[::-1] to wyplaty dla -Z
        w_warstwach = np.var(D.reshape(m, -1), axis=1) #kolejne wiersze to kolejne warstwy
        tabela.append({"C": C, "cena dokladna": cena_dokladna_n1(C),
                       "I2/Var": np.mean(D)**2 / wariancja, "rho": rho,
                       "miedzy warstwami": 1 - np.mean(w_warstwach) / wariancja,
                       "warstwy bez wariancji": np.sum(w_warstwach == 0),
                       "antytetyczne": wariancja / (wariancja + kowariancja),
                       "kontrolne": 1 / (1 - rho**2),
                       "stratyfikacja proporc.": wariancja / np.mean(w_warstwach),
                       "stratyfikacja optym.": (1 - czesc_pilotazu) * wariancja / np.mean(np.sqrt(w_warstwach))**2})
    return pd.DataFrame(tabela)

def licz_tabele_podzialu(lista_C, N, m, czesc_pilotazu, minimum):
    """Odchylenie wyplat w warstwach i liczba symulacji w kazdej z nich, dla n = 1."""
    tabela = []
    for C in lista_C:
        _, D = wyplaty_n1(C)
        odchylenia = np.std(D.reshape(m, -1), axis=1)
        do_podzialu = (1 - czesc_pilotazu) * N - minimum * m
        optymalnie = minimum + do_podzialu * odchylenia / np.sum(odchylenia)
        for i in range(m):
            tabela.append({"C": C, "warstwa": i + 1, "odchylenie": odchylenia[i],
                           "liczba proporc.": N / m, "liczba optym.": optymalnie[i]})
    return pd.DataFrame(tabela)



#ustawienia wspolne, TABELE
# kod uporzadkowany przez claude
np.random.seed(2026)
os.makedirs("wyniki", exist_ok=True)

N = 10**5
M = 20 #liczba niezaleznych uruchomien kazdego przypadku
lista_n = [1, 2, 5, 10, 20, 50]
lista_C = [np.inf, 150, 120]

wszystkie_metody = {"cmc": symulacja_cmc_bariera,
                    "antytetyczne": symulacja_antytetyczna,
                    "kontrolne": symulacja_kontrolne,
                    "stratyfikacja proporc.": symulacja_warstwowa_prop,
                    "stratyfikacja optym.": symulacja_warstwowa_opt}
warstwowe = {nazwa: wszystkie_metody[nazwa] for nazwa in ["stratyfikacja proporc.", "stratyfikacja optym."]}
cmc = ({"metoda": "cmc"}, symulacja_cmc_bariera)

#porownanie metod dla kazdego n i C, dla n=1 takze stratyfikacja z pierscieniami
metody = [({"metoda": nazwa}, funkcja) for nazwa, funkcja in wszystkie_metody.items()]
z_pierscieniami = [({"metoda": nazwa + " pierscienie"}, partial(funkcja, pierscienie=True))
                   for nazwa, funkcja in warstwowe.items()]
wiersze = []
for n in lista_n:
    for C in lista_C:
        przypadki = metody + z_pierscieniami if n == 1 else metody
        wiersze += licz_tabele_M(przypadki, N, n, C, M)
zapisz(pd.DataFrame(wiersze), "tab_porownanie_M20")

#ile warstw
przypadki = [cmc] + [({"metoda": nazwa, "m": m}, partial(funkcja, m=m))
                     for nazwa, funkcja in warstwowe.items() for m in [2, 5, 10, 20, 50]]
wiersze = licz_tabele_M(przypadki, N, 1, np.inf, M) + licz_tabele_M(przypadki, N, 50, np.inf, M)
zapisz(pd.DataFrame(wiersze), "tab_liczba_warstw_M20")

#jaki pilotaz: przypadek latwy (n=1 bez bariery) i trudny (n=50, C=120, rzadkie wyplaty)
przypadki = [cmc] + [({"metoda": "stratyfikacja optym.", "pilotaz": czesc},
                      partial(symulacja_warstwowa_opt, czesc_pilotazu=czesc))
                     for czesc in [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5]]
wiersze = licz_tabele_M(przypadki, N, 1, np.inf, M) + licz_tabele_M(przypadki, N, 50, 120, M)
zapisz(pd.DataFrame(wiersze), "tab_pilotaz_M20")

#czy SE i przedzialy ufnosci sa ok
zapisz(licz_tabele_pokrycia(wszystkie_metody, N=10**4, n=1, C=np.inf, M=1000), "tab_wiarygodnosc_SE")

#jak czesto opcja przepada
zapisz(licz_tabele_bariery(N, lista_n, [150, 120]), "tab_przepadanie")

#n=1 bez losowania: redukcje ze wzorow i podzial symulacji na warstwy
#m, pilotaz i minimum takie same jak domyslne w symulacja_warstwowa_opt
zapisz(licz_tabele_teorii(lista_C, m=10, czesc_pilotazu=0.1), "tab_teoria_n1")
zapisz(licz_tabele_podzialu(lista_C, N, m=10, czesc_pilotazu=0.1, minimum=10), "tab_warstwy_n1")


#--- NIEUZYWANE W RAPORCIE (stara wersja) ---
# def redukcja(SE_cmc, SE_met):
#     return (SE_cmc/SE_met)**2
#
# def licz_tabele(slownik_metod,lista_N,lista_n, lista_C):
#     tabela=[]
#     for N in lista_N:
#         for n in lista_n:
#             for C in lista_C:
#                 SE_cmc=np.nan # jakby cmc nie bylo w slowniku
#                 for nazwa, funkcja in slownik_metod.items():
#                     cena_metody, SE_metody = funkcja(N,n,C)
#                     if nazwa=="cmc":
#                         SE_cmc=SE_metody
#                     wiersz={"metoda": nazwa, "N":N, "n":n, "C": C, "cena": cena_metody, "SE":SE_metody,
#                             "redukcja wzg cmc": redukcja(SE_cmc,SE_metody)}
#                     tabela.append(wiersz)
#     return pd.DataFrame(tabela)
#
# #do tab_liczba_warstw i tab_ksztalt_warstw, przez claude
# def licz_tabele_warstw(slownik_metod,N,lista_n,C,lista_m):
#     tabela=[]
#     for n in lista_n:
#         _, SE_cmc = symulacja_cmc_bariera(N,n,C)
#         for nazwa, funkcja in slownik_metod.items():
#             for m in lista_m:
#                 _, SE_metody = funkcja(N,n,C,m)
#                 wiersz={"metoda": nazwa, "n": n, "m": m, "SE": SE_metody,
#                         "redukcja wzg cmc": redukcja(SE_cmc,SE_metody)}
#                 tabela.append(wiersz)
#     return pd.DataFrame(tabela)
#
# def licz_tabele_ksztaltu(slownik_metod,N,lista_ustawien,C):
#     tabela=[]
#     for pierscienie, n in lista_ustawien:
#         _, SE_cmc = symulacja_cmc_bariera(N,n,C)
#         warstwy="pierscienie" if pierscienie else "przedzialy"
#         for nazwa, funkcja in slownik_metod.items():
#             _, SE_metody = funkcja(N,n,C,pierscienie=pierscienie)
#             wiersz={"metoda": nazwa, "warstwy": warstwy, "n": n, "SE": SE_metody,
#                     "redukcja wzg cmc": redukcja(SE_cmc,SE_metody)}
#             tabela.append(wiersz)
#     return pd.DataFrame(tabela)
#
# #zbieznosc: SE metod dla roznych N
# lista_N_zbieznosc=[10**3,10**4,10**5,10**6]
# lista_n_zbieznosc=[1]
# lista_C_zbieznosc=[np.inf]
#
# tab_zbieznosc=licz_tabele(wszystkie_metody,lista_N_zbieznosc,lista_n_zbieznosc,lista_C_zbieznosc)
# tab_zbieznosc.to_csv("wyniki/tab_zbieznosc.csv", index=False)
# print(tab_zbieznosc.to_string())
#
# #porownanie metod dla n=1
# lista_N_porownanie_n1=[10**5]
# lista_n_porownanie_n1=[1]
# lista_C_porownanie_n1=[np.inf,120,150]
#
# tab_porownanie_n1=licz_tabele(wszystkie_metody,lista_N_porownanie_n1,lista_n_porownanie_n1,lista_C_porownanie_n1)
# tab_porownanie_n1.to_csv("wyniki/tab_porownanie_n1.csv", index=False)
# print(tab_porownanie_n1.to_string())
#
# #cena od n dla roznych C
# lista_N_cena_od_n=[10**5]
# lista_n_cena_od_n=[1,2,5,10,20,50]
# lista_C_cena_od_n=[np.inf,150,120]
#
# anty={"antytetyczne": symulacja_antytetyczna}
#
# tab_cena_od_n=licz_tabele(anty,lista_N_cena_od_n,lista_n_cena_od_n,lista_C_cena_od_n)
# tab_cena_od_n=tab_cena_od_n.drop(columns=["redukcja wzg cmc"])
# tab_cena_od_n.to_csv("wyniki/tab_cena_od_n.csv", index=False)
# print(tab_cena_od_n.to_string())
#
#
# #porownanie metod dla n>1
# lista_N_porownanie_n20_n50=[10**5]
# lista_n_porownanie_n20_n50=[20,50]
# lista_C_porownanie_n20_n50=[np.inf,150,120]
#
# tab_porownanie_n20_n50=licz_tabele(wszystkie_metody,lista_N_porownanie_n20_n50,lista_n_porownanie_n20_n50,lista_C_porownanie_n20_n50)
# tab_porownanie_n20_n50.to_csv("wyniki/tab_porownanie_n20_n50.csv", index=False)
# print(tab_porownanie_n20_n50.to_string())
#
# #od jakiego C kontrl lepsza z anty
# lista_N_redukcja_od_C=[10**5]
# lista_n_redukcja_od_C=[50]
# lista_C_redukcja_od_C=[120,150,160,170,180,190,200,250,300]
#
# slownik_ak={"cmc": symulacja_cmc_bariera, "antytetyczne": symulacja_antytetyczna,
#         "kontrolne": symulacja_kontrolne}
#
# tab_redukcja_od_C=licz_tabele(slownik_ak,lista_N_redukcja_od_C,lista_n_redukcja_od_C,lista_C_redukcja_od_C)
# tab_redukcja_od_C.to_csv("wyniki/tab_redukcja_od_C.csv", index=False)
# print(tab_redukcja_od_C.to_string())
#
# #ile warstw
# N_liczba_warstw=10**5
# lista_n_liczba_warstw=[1,50]
# C_liczba_warstw=np.inf
# lista_m_liczba_warstw=[2,5,10,20,50]
#
# tab_liczba_warstw=licz_tabele_warstw(warstwowe,N_liczba_warstw,lista_n_liczba_warstw,C_liczba_warstw,lista_m_liczba_warstw)
# tab_liczba_warstw.to_csv("wyniki/tab_liczba_warstw.csv", index=False)
# print(tab_liczba_warstw.to_string())
#
# #przedzialy czy pierscienie
# N_ksztalt_warstw=10**5
# lista_ustawien_ksztalt_warstw=[(False,1),(True,1),(True,2),(True,3),(True,5),(True,10),(True,20)]
# C_ksztalt_warstw=np.inf
#
# tab_ksztalt_warstw=licz_tabele_ksztaltu(warstwowe,N_ksztalt_warstw,lista_ustawien_ksztalt_warstw,C_ksztalt_warstw)
# tab_ksztalt_warstw.to_csv("wyniki/tab_ksztalt_warstw.csv", index=False)
# print(tab_ksztalt_warstw.to_string())
