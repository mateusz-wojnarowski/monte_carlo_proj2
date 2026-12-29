from main import (symulacja_cmc_bariera,symulacja_antytetyczna,symulacja_kontrolne,
                  symulacja_warstwowa_opt,symulacja_warstwowa_prop, pokrycie, ceny_akcji,
                  zbierz_symulacje, cena_black_scholes, S_0, K, r, sigma2)
import numpy as np
import pandas as pd

np.random.seed(1410)

def redukcja(SE_cmc, SE_met):
    return (SE_cmc/SE_met)**2

def licz_tabele(slownik_metod,lista_N,lista_n, lista_C):
    tabela=[]
    for N in lista_N:
        for n in lista_n:
            for C in lista_C:
                SE_cmc=np.nan # jakby cmc nie bylo w slowniku
                for nazwa, funkcja in slownik_metod.items():
                    cena_metody, SE_metody = funkcja(N,n,C)
                    if nazwa=="cmc":
                        SE_cmc=SE_metody
                    wiersz={"metoda": nazwa, "N":N, "n":n, "C": C, "cena": cena_metody, "SE":SE_metody,
                            "redukcja wzg cmc": redukcja(SE_cmc,SE_metody)}
                    tabela.append(wiersz)
    return pd.DataFrame(tabela)

#do tabeli 6, przez claude
def licz_tabele_pokrycia(slownik_metod,N,n,C,M):
    tabela=[]
    cena_dokladna=cena_black_scholes(S_0,K,r,sigma2)
    for nazwa, funkcja in slownik_metod.items():
        ceny, bledy = zbierz_symulacje(funkcja,N,n,C,M)
        wiersz={"metoda": nazwa, "srednia cen": np.mean(ceny), "odchylenie cen": np.std(ceny, ddof=1),
                "srednie SE": np.mean(bledy), "pokrycie": pokrycie(ceny,bledy,cena_dokladna)}
        tabela.append(wiersz)
    return pd.DataFrame(tabela)

#do tabeli 7,8  przez claude
def licz_tabele_warstw(slownik_metod,N,lista_n,C,lista_m):
    tabela=[]
    for n in lista_n:
        _, SE_cmc = symulacja_cmc_bariera(N,n,C)
        for nazwa, funkcja in slownik_metod.items():
            for m in lista_m:
                _, SE_metody = funkcja(N,n,C,m)
                wiersz={"metoda": nazwa, "n": n, "m": m, "SE": SE_metody,
                        "redukcja wzg cmc": redukcja(SE_cmc,SE_metody)}
                tabela.append(wiersz)
    return pd.DataFrame(tabela)

def licz_tabele_ksztaltu(slownik_metod,N,lista_ustawien,C):
    tabela=[]
    for pierscienie, n in lista_ustawien:
        _, SE_cmc = symulacja_cmc_bariera(N,n,C)
        warstwy="pierscienie" if pierscienie else "przedzialy"
        for nazwa, funkcja in slownik_metod.items():
            _, SE_metody = funkcja(N,n,C,pierscienie=pierscienie)
            wiersz={"metoda": nazwa, "warstwy": warstwy, "n": n, "SE": SE_metody,
                    "redukcja wzg cmc": redukcja(SE_cmc,SE_metody)}
            tabela.append(wiersz)
    return pd.DataFrame(tabela)

#TABRLA 9
def licz_tabele_bariery(N,lista_n,lista_C):
    tabela=[]
    for n in lista_n:
        Z=np.random.normal(0,1,(N,n))
        najwyzsza=np.max(ceny_akcji(Z,S_0,r,sigma2), axis=1)
        for C in lista_C:
            wiersz={"n": n, "C": C, "procent przepadlych": 100*np.mean(najwyzsza>=C)}
            tabela.append(wiersz)
    return pd.DataFrame(tabela)

wszystkie_metody={"cmc": symulacja_cmc_bariera, "antytetyczne": symulacja_antytetyczna,
        "kontrolne": symulacja_kontrolne, "stratyfikacja optym." : symulacja_warstwowa_opt,
        "stratyfikacja proporc.": symulacja_warstwowa_prop}


#TABELA 1
lista_N_1=[10**3,10**4,10**5,10**6]
lista_n_1=[1]
lista_C_1=[np.inf]

tabela1=licz_tabele(wszystkie_metody,lista_N_1,lista_n_1,lista_C_1)
tabela1.to_csv("tabela1.csv", index=False)
print(tabela1.to_string())

#tabela 2
lista_N_2=[10**5]
lista_n_2=[1]
lista_C_2=[np.inf,120,150]

tabela2=licz_tabele(wszystkie_metody,lista_N_2,lista_n_2,lista_C_2)
tabela2.to_csv("tabela2.csv", index=False)
print(tabela2.to_string())

#tabela 3
lista_N_3=[10**5]
lista_n_3=[1,2,5,10,20,50]
lista_C_3=[np.inf,150,120]

anty={"antytetyczne": symulacja_antytetyczna}

tabela3=licz_tabele(anty,lista_N_3,lista_n_3,lista_C_3)
tabela3=tabela3.drop(columns=["redukcja wzg cmc"])
tabela3.to_csv("tabela3.csv", index=False)
print(tabela3.to_string())


#takie jak tabela2 ale n>1
lista_N_4=[10**5]
lista_n_4=[20,50]
lista_C_4=[np.inf,150,120]

tabela4=licz_tabele(wszystkie_metody,lista_N_4,lista_n_4,lista_C_4)
tabela4.to_csv("tabela4.csv", index=False)
print(tabela4.to_string())

#od jakiego C kontrl lepsza z anty
lista_N_5=[10**5]
lista_n_5=[50]
lista_C_5=[120,150,160,170,180,190,200,250,300]

slownik_ak={"cmc": symulacja_cmc_bariera, "antytetyczne": symulacja_antytetyczna,
        "kontrolne": symulacja_kontrolne}

tabela5=licz_tabele(slownik_ak,lista_N_5,lista_n_5,lista_C_5)
tabela5.to_csv("tabela5.csv", index=False)
print(tabela5.to_string())

#6 czy SE i przedzialy sa wiarygodne
N_6=10**4
n_6=1
C_6=np.inf
M_6=1000

tabela6=licz_tabele_pokrycia(wszystkie_metody,N_6,n_6,C_6,M_6)
tabela6.to_csv("tabela6.csv", index=False)
print(tabela6.to_string())

#ile warstw
N_7=10**5
lista_n_7=[1,50]
C_7=np.inf
lista_m_7=[2,5,10,20,50]

warstwowe={"stratyfikacja optym.": symulacja_warstwowa_opt,
        "stratyfikacja proporc.": symulacja_warstwowa_prop}

tabela7=licz_tabele_warstw(warstwowe,N_7,lista_n_7,C_7,lista_m_7)
tabela7.to_csv("tabela7.csv", index=False)
print(tabela7.to_string())

#przedzialy czy pierscienie
N_8=10**5
lista_ustawien_8=[(False,1),(True,1),(True,2),(True,3),(True,5),(True,10),(True,20)]
C_8=np.inf

tabela8=licz_tabele_ksztaltu(warstwowe,N_8,lista_ustawien_8,C_8)
tabela8.to_csv("tabela8.csv", index=False)
print(tabela8.to_string())

#9 kupon przepada
N_9=10**5
lista_n_9=[1,2,5,10,20,50]
lista_C_9=[150,120]

tabela9=licz_tabele_bariery(N_9,lista_n_9,lista_C_9)
tabela9.to_csv("tabela9.csv", index=False)
print(tabela9.to_string())
