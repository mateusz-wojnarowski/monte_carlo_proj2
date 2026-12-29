import numpy as np
from scipy.stats import chi2, norm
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

def zbierz_symulacje(metoda,N,n,C,M): #to samo co powtorz ale tylko pare zwracam
    ceny, bledy=np.array([metoda(N, n, C) for _ in range(M)]).T
    return ceny, bledy

def pokrycie(ceny, bledy, cena_dokladna): # dla tabeli 6
    d=np.abs(ceny-cena_dokladna)
    tablica=d<1.96*bledy
    return np.mean(tablica) #0.95 chce


# --- stratyfikacja, przez claude ---
#-----------------------------------
def losuj_z_warstwy(i, ile, n, m, pierscienie=False):
    """Losuje 'ile' przyszlosci z i-tej z m rownie prawdopodobnych warstw (i = 1, ..., m).

    pierscienie=True wymusza pierscienie takze dla n = 1 (do tabeli 8).
    """
    U = np.random.uniform(0, 1, ile)
    p = (i - 1 + U) / m
    if n == 1 and not pierscienie:
        # warstwy to przedzialy na osi Z (wyklad 3, slajd 34)
        return norm.ppf(p).reshape(ile, 1)
    # warstwy to pierscienie (opis projektu, punkt 2.2)
    xi = np.random.normal(0, 1, (ile, n))
    kierunek = xi / np.linalg.norm(xi, axis=1, keepdims=True)
    dlugosc = np.sqrt(chi2.ppf(p, n)).reshape(ile, 1)
    return dlugosc * kierunek

def licz_warstwy(liczby_losowan, n, C, pierscienie=False):
    """Cena i SE, gdy z i-tej warstwy pochodzi liczby_losowan[i-1] przyszlosci."""
    m = len(liczby_losowan)
    ceny, bledy = np.array([
        licz_cena_se(wartosci_kuponu(losuj_z_warstwy(i, ile, n, m, pierscienie), C))
        for i, ile in enumerate(liczby_losowan, start=1)
    ]).T
    cena = np.mean(ceny)
    SE = np.sqrt(np.sum(bledy**2)) / m
    return cena, SE

def symulacja_warstwowa_prop(N, n, C, m=10, pierscienie=False):
    """Alokacja proporcjonalna: tyle samo losowan w kazdej warstwie."""
    return licz_warstwy([N // m] * m, n, C, pierscienie)

def symulacja_warstwowa_opt(N, n, C, m=10, czesc_pilotazu=0.1, minimum=10, pierscienie=False):
    """Alokacja optymalna: wiecej losowan tam, gdzie wartosci bardziej skacza."""
    # pilotaz: szacujemy odchylenie w kazdej warstwie
    ile_pilotaz = int(N * czesc_pilotazu) // m
    s = np.array([
        np.std(wartosci_kuponu(losuj_z_warstwy(i, ile_pilotaz, n, m, pierscienie), C), ddof=1)
        for i in range(1, m + 1)
    ])
    if np.sum(s) == 0:
        s = np.ones(m)
    # pilotaz wliczamy w N; kazda warstwa dostaje co najmniej 'minimum' losowan
    do_podzialu = N - ile_pilotaz * m - minimum * m
    liczby_losowan = minimum + (do_podzialu * s / np.sum(s)).astype(int)
    return licz_warstwy(liczby_losowan, n, C, pierscienie)


#----------------------------------------

def cena_black_scholes(S,K,r,sigma2):
    sigma=np.sqrt(sigma2)
    d1=(np.log(S/K)+r+(sigma2/2))/sigma
    d2=d1-sigma
    cena=S*norm.cdf(d1)-K*np.exp(-r)*norm.cdf(d2)
    return cena #to juz cena dzisiejsza

if __name__ == "__main__":

    #ziarno
    np.random.seed(1410)



    print(f"dokladna z bc: n=1 {cena_black_scholes(S_0, K, r, sigma2):.4f}")

    for metoda in [symulacja_cmc_bariera, symulacja_antytetyczna, symulacja_kontrolne]:
        for C in [np.inf, 150, 120]:
            srednia, odchylenie, srednie_SE = powtorz_symulacje(metoda, N, 1, C, M)
            print(f"{metoda.__name__}, C={C}: srednia={srednia:.3f}, "
                  f"odchylenie cen={odchylenie:.3f}, srednie SE={srednie_SE:.3f}")
    for metoda in [symulacja_warstwowa_prop, symulacja_warstwowa_opt]:
        for C in [np.inf, 150, 120]:
            srednia, odchylenie, srednie_SE = powtorz_symulacje(metoda, N, 1, C, M)
            print(f"{metoda.__name__}, C={C}: srednia={srednia:.3f}, "
                  f"odchylenie cen={odchylenie:.3f}, srednie SE={srednie_SE:.3f}")