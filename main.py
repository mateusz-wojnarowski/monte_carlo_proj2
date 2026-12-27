import numpy as np

#parametry projektu
S_0=100
r=0.05
sigma2=0.125
K=100

#parametry symulacji
N = 10000
M = 200

#wycena kuponu
def ceny_akcji(Z, S_0, r, sigma2):
    n=Z.shape[1] #w n chiwlach
    k=np.arange(1,n+1)
    B=np.cumsum(Z, axis=1)/np.sqrt(n)
    return S_0*np.exp((r-sigma2/2)*(k/n)+np.sqrt(sigma2)*B)

def zysk_z_bariera(ceny, K, C): #po 1 roku
    najwyzsza = np.max(ceny, axis=1)
    zysk = np.maximum(ceny[:, -1] - K, 0)
    return np.where(najwyzsza >= C, 0, zysk)

def wartosci_kuponu(Z, C):
    ceny = ceny_akcji(Z, S_0, r, sigma2)
    W = zysk_z_bariera(ceny, K, C)
    return np.exp(-r)*W #wartosc dzis

def licz_cena_se(wartosci):
    cena=np.mean(wartosci)
    s=np.std(wartosci,ddof=1)
    #wartosci musza byc z nzal. losowań
    SE=s/np.sqrt(len(wartosci))
    return cena, SE

#metody

def symulacja_cmc_bariera(N, n, C):
    Z=np.random.normal(0,1,(N, n))
    D=wartosci_kuponu(Z,C)
    return licz_cena_se(D)

def symulacja_antytetyczna(N,n,C):
    pary = N // 2
    Z = np.random.normal(0, 1, (pary,n))
    D_plus = wartosci_kuponu(Z, C)
    D_minus = wartosci_kuponu(-Z, C)
    D_srednia = (D_plus + D_minus) / 2
    return licz_cena_se(D_srednia)

def symulacja_kontrolne(N,n,C):
    Z = np.random.normal(0, 1, (N, n))
    D=wartosci_kuponu(Z, C)
    X=np.sum(Z, axis=1)/np.sqrt(n)
    #poprawka:
    c=-np.cov(D,X)[0,1]/np.var(X,ddof=1) #uz. skad...
    D_poprawka=D+c*X
    return licz_cena_se(D_poprawka)

def powtorz_symulacje(metoda,N,n,C,M):
    ceny, bledy=np.array([metoda(N, n, C) for _ in range(M)]).T
    return np.mean(ceny), np.std(ceny, ddof=1), np.mean(bledy)



C = np.inf
srednia, odchylenie, srednie_SE = powtorz_symulacje(symulacja_cmc_bariera, N, 1, C, M)
print(f"zwykle CMC:   srednia={srednia:.3f}, odchylenie cen={odchylenie:.3f}, srednie SE={srednie_SE:.3f}")
srednia, odchylenie, srednie_SE = powtorz_symulacje(symulacja_antytetyczna, N, 1, C, M)
print(f"antytetyczna: srednia={srednia:.3f}, odchylenie cen={odchylenie:.3f}, srednie SE={srednie_SE:.3f}")
srednia, odchylenie, srednie_SE = powtorz_symulacje(symulacja_kontrolne, N, 1, C, M)
print(f"kontrolna:    srednia={srednia:.3f}, odchylenie cen={odchylenie:.3f}, srednie SE={srednie_SE:.3f}")



