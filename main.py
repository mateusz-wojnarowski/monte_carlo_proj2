import numpy as np
S_0=100
r=0.05
sigma2=0.125
K=100

def cena_za_rok(Z,S_0,r,sigma2):
    return S_0*np.exp((r-sigma2/2)+np.sqrt(sigma2)*Z) #S_1

def zysk_za_rok(S_1,K):
    return np.maximum(S_1-K,0) #W

def zysk_z_bariera(ceny, K, C):
    najwyzsza = np.max(ceny, axis=1)
    zysk = np.maximum(ceny[:, -1] - K, 0)
    return np.where(najwyzsza >= C, 0, zysk)

def zysk_dzis(W,r):
    return np.exp(-r)*W #D

def licz_cena_se(wartosci):
    cena=np.mean(wartosci)
    s=np.std(wartosci,ddof=1)
    #wartosci musza byc z nzal. losowań
    SE=s/np.sqrt(len(wartosci))
    return cena, SE



def symulacja_cmc(N):
    Z=np.random.normal(0,1,N)
    S_1=cena_za_rok(Z,S_0,r,sigma2)
    W=zysk_za_rok(S_1,K)
    D=zysk_dzis(W,r)
    cena=np.mean(D)
    s=np.std(D,ddof=1) #ddof1
    SE=s/np.sqrt(N)
    return cena,SE

N = 10000
M = 200
wynik_cmc = [symulacja_cmc(N) for _ in range(M)]
np_cmc = np.array(wynik_cmc)
srednie_cmc = np_cmc[:, 0]
srednia_cmc = np.mean(srednie_cmc)
se_kol_cmc = np_cmc[:, 1]
SE_cmc = np.mean(se_kol_cmc)
std_cmc = np.std(srednie_cmc, ddof=1)
min_cmc, max_cmc = np.min(srednie_cmc), np.max(srednie_cmc)

print(f"CMC srednia z {M} uruchomien: {srednia_cmc:.4f}, SE jednego uruchomienia: {SE_cmc:.4f}")
print(f" przewidywany jako średnia z {M} SE: {SE_cmc:.2f}, min {np.min(se_kol_cmc):.2f}, max{np.max(se_kol_cmc):.2f}")
print(f" zaobserwowany jako odchylenie {M} cen: {std_cmc:.2f} , min {min_cmc:.2f}, max{max_cmc:.2f}"
)

# podzial czasu na n kawalkow

def cena_k_za_rok(suma_k, k, n, S_0, r, sigma2):
    Bkn=suma_k/np.sqrt(n)
    S_k=S_0*np.exp((r-sigma2/2)*(k/n) + np.sqrt(sigma2)*Bkn)
    return S_k

#def ceny_partial_za_rok(Z, S_0, r, sigma2):
#    n=Z.shape[0]
#    sumy= np.cumsum(Z)
#    S_partial= [cena_k_za_rok(sumy[i], i+1,n, S_0,r,sigma2) for i in range(n)]
#    return np.array(S_partial)

def ceny_partial_za_rok(Z, S_0, r, sigma2):
    n=Z.shape[1]
    k = np.arange(1, n+1)
    sumy=np.cumsum(Z, axis=1)
    return cena_k_za_rok(sumy, k, n, S_0, r, sigma2)

#Z_test = np.array([0.8,1,0,-0.5])
#S_partial = ceny_partial_za_rok(Z_test, S_0, r, sigma2)
#print(S_partial)
#for C in [150, np.inf, 120]:
#    wartosc = zysk_dzis(zysk_z_bariera(S_partial, K, C), r)
#    print(f"C={C}: wartosc kuponu dzis = {wartosc:.2f}")

def symulacja_cmc_bariera(N, n, C):
    Z=np.random.normal(0,1,(N, n)) #Nxn
    ceny = ceny_partial_za_rok(Z, S_0, r, sigma2)
    W=zysk_z_bariera(ceny, K, C)
    D=zysk_dzis(W,r)
    return licz_cena_se(D)

def wartosci_kuponu(Z, C):
    ceny = ceny_partial_za_rok(Z, S_0, r, sigma2)
    W = zysk_z_bariera(ceny, K, C)
    return zysk_dzis(W, r)

def symulacja_antytetyczna(N,C):
    pary = N // 2
    Z = np.random.normal(0, 1, (pary, 1))
    D_plus = wartosci_kuponu(Z, C)
    D_minus = wartosci_kuponu(-Z, C)
    D_srednia = (D_plus + D_minus) / 2
    return licz_cena_se(D_srednia)
for C in [np.inf, 150, 120]:
    cena, SE = symulacja_antytetyczna(N, C)
    print(f"antytetyczna, C={C}: cena={cena:.2f}, SE={SE:.3f}")





def symulacja_kontrolne(N,n,C):
    Z = np.random.normal(0, 1, (N, n))
    D=wartosci_kuponu(Z, C)
    X=np.sum(Z, axis=1)/np.sqrt(n)
    #poprawka:
    c=-np.cov(D,X)[0,1]/np.var(X,ddof=1) #uz. skad...
    D_poprawka=D+c*X
    return licz_cena_se(D_poprawka)


for C in [np.inf, 150, 120]:
    cena, SE = symulacja_kontrolne(N,1, C)
    print(f"kontrolne, C={C}: cena={cena:.2f}, SE={SE:.3f}")


