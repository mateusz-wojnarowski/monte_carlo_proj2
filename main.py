import numpy as np
S_0=100
r=0.05
sigma2=0.125
K=100

def cena_za_rok(Z,S_0,r,sigma2):
    return S_0*np.exp((r-sigma2/2)+np.sqrt(sigma2)*Z) #S_1



#jensens po raz 2: E[exp(sZ)]= e^s2/2 > 1 =e^0=exp(sE[Z])
#w S1 odejmujemy -s2/2 zeby popzbyc sie nier. z jensena i E[S1]=S0 e^r

def zysk_za_rok(S_1,K):
    return np.maximum(S_1-K,0) #W

def zysk_dzis(W,r):
    return np.exp(-r)*W #D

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

print(f"CMC srednia: {srednia_cmc:.4f}, SE: {SE_cmc:.4f}")
print(f" przewidywany jako średnia z {M} SE: {SE_cmc:.2f}, min {np.min(se_kol_cmc):.2f}, max{np.max(se_kol_cmc):.2f}")
print(f" zaobserwowany jako odchylenie {M} cen: {std_cmc:.2f} , min {min_cmc:.2f}, max{max_cmc:.2f}"
)