from main import *
import numpy as np
import pandas as pd
metody={"cmc": symulacja_cmc_bariera, "antytetyczne": symulacja_antytetyczna,
        "kontrolne": symulacja_kontrolne, "stratyfikacja optym." : symulacja_warstwowa_opt,
        "stratyfikacja proporc.": symulacja_warstwowa_prop}

bariery=[np.inf, 120, 150]

def redukcja(SE_cmc, SE_met):
    return (SE_cmc/SE_met)**2
N=100000
C=np.inf


np.random.seed(1410)

tabela1=[]
podzial=[1,20,50]

for n in podzial:
    for C in bariery:
        for nazwa, funkcja in metody.items():
            cena_metody, SE_metody = funkcja(N,n,C)
            if nazwa=="cmc":
                SE_cmc=SE_metody
            wiersz={"metoda": nazwa, "n":n, "C": C, "cena": cena_metody, "SE":SE_metody,
                    "redukcja wzg cmc": redukcja(SE_cmc,SE_metody)}
            tabela1.append(wiersz)

tabela2=pd.DataFrame(tabela1)
tabela2.to_csv("tabela2.csv")


print(tabela2)