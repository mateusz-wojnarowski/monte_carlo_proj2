from main import symulacja_cmc_bariera,symulacja_antytetyczna,symulacja_kontrolne,symulacja_warstwowa_opt,symulacja_warstwowa_prop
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

wszystkie_metody={"cmc": symulacja_cmc_bariera, "antytetyczne": symulacja_antytetyczna,
        "kontrolne": symulacja_kontrolne, "stratyfikacja optym." : symulacja_warstwowa_opt,
        "stratyfikacja proporc.": symulacja_warstwowa_prop}

lista_N_1=[10**3,10**4,10**5,10**6]
lista_n_1=[1]
lista_C_1=[np.inf]

tabela1=licz_tabele(wszystkie_metody,lista_N_1,lista_n_1,lista_C_1)
tabela1.to_csv("tabela1.csv", index=False)
print(tabela1.to_string())

lista_N_2=[10**5]
lista_n_2=[1]
lista_C_2=[np.inf,120,150]

tabela2=licz_tabele(wszystkie_metody,lista_N_2,lista_n_2,lista_C_2)
tabela2.to_csv("tabela2.csv", index=False)
print(tabela2.to_string())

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