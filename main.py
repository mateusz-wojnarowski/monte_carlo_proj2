import math
import random

S_0=100
r=0.05
sigma2=0.125
K=100

def cena_rok_Z(Z,S_0,r,sigma2):
    return S_0*math.exp((r-sigma2/2)+math.sqrt(sigma2)*Z) #S_1
#jensens po raz 2: E[exp(sZ)]= e^s2/2 > 1 =e^0=exp(sE[Z])
#w S1 odejmujemy -s2/2 zeby popzbyc sie nier. z jensena i E[S1]=S0 e^r
def zysk_rok(S_1,K):
    return max(S_1-K,0)

def zysk_dzis(W,r):
    return math.exp(-r)*W
#test dla jednego
Z=0.5
S_1=cena_rok_Z(Z,S_0,r,sigma2)
W=zysk_rok(S_1,K)
D=zysk_dzis(W,r)
print(f"zysk za rok, Z={Z} : {W}, wartosc dzis: {D}")




#usrednianie ceny kupony
#srednią z Z/ z S_1/ z wartosci dzis
N=10000
suma_D=0
suma_W=0
suma_Z=0
suma_S=0
for _ in range(N):
    Z=random.gauss(0,1)
    suma_Z+=Z #0
    S_1=cena_rok_Z(Z,S_0,r,sigma2)
    suma_S+=S_1
    W=zysk_rok(S_1,K)
    suma_W+=W
    D=zysk_dzis(W,r)
    suma_D+=D


srednia_dzis=suma_D/N
srednia_rok=suma_W/N
srednia_Z=suma_Z/N
srednia_S=suma_S/N
print(f"srednia po dzis: {srednia_dzis:.2f}")
zysk_srednia_rok=zysk_dzis(srednia_rok,r)
print(f"srednia po rok: {zysk_srednia_rok:.2f}") # to samo, bo E( dyskt .. ) =dyskont(E(..))
zysk_srednia_Z = zysk_dzis(zysk_rok(cena_rok_Z(srednia_Z,S_0,r,sigma2),K),r)
print(f"srednia po Z: {zysk_srednia_Z}")
print(f"srednia po S_1: {zysk_dzis(zysk_rok(srednia_S,K),r):.2f}")
# jen: wyp EX <= E wyp X, wyp- f. wypukla
#srednia_dzis=srednia po rok, bo liniowe
#srednia po S1, tu wyp to dyskont i wyplata za rok : zysk rok
# zysk_rok(E[S1])<=E[zysk_rok(S1)]
#srednia po Z najmniejsza bo jensen 2 razy:
# cena akcji o zysk rok E[Z] < jen dla cena < jen dla zysk_rok< E(zysk(S1))