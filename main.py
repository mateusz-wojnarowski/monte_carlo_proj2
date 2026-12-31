import numpy as np
from scipy.stats import chi2, norm

#parametry projektu
S_0 = 100
r = 0.05
sigma2 = 0.125
K = 100

#--- wycena opcji ---
def ceny_akcji(Z, S_0, r, sigma2):
    n = Z.shape[1] #liczba chwil, w ktorych znamy cene
    k = np.arange(1, n + 1)
    B = np.cumsum(Z, axis=1) / np.sqrt(n)
    return S_0 * np.exp((r - sigma2 / 2) * (k / n) + np.sqrt(sigma2) * B)

def zysk_z_bariera(ceny, K, C): #po 1 roku
    najwyzsza = np.max(ceny, axis=1)
    zysk = np.maximum(ceny[:, -1] - K, 0)
    return np.where(najwyzsza >= C, 0, zysk)

def wartosci_opcji(Z, C):
    ceny = ceny_akcji(Z, S_0, r, sigma2)
    W = zysk_z_bariera(ceny, K, C)
    return np.exp(-r) * W #wartosc dzis

def licz_cena_se(wartosci):
    #wartosci musza pochodzic z niezaleznych losowan
    cena = np.mean(wartosci)
    s = np.std(wartosci, ddof=1)
    SE = s / np.sqrt(len(wartosci))
    return cena, SE


#--- metody ---

def symulacja_cmc_bariera(N, n, C):
    Z=np.random.normal(0, 1, (N, n))
    D=wartosci_opcji(Z, C)
    return licz_cena_se(D)

def symulacja_antytetyczna(N, n, C):
    pary=N//2
    Z=np.random.normal(0, 1, (pary, n))
    D_plus=wartosci_opcji(Z, C)
    D_minus=wartosci_opcji(-Z, C)
    D_srednia=(D_plus+D_minus)/2
    return licz_cena_se(D_srednia)

def symulacja_kontrolne(N, n, C):
    Z=np.random.normal(0, 1, (N,n))
    D=wartosci_opcji(Z, C)
    X=np.sum(Z,axis=1)/np.sqrt(n) #B(1), srednia rowna 0
    c= -np.cov(D,X)[0,1]/np.var(X, ddof=1) #c ze wariancjanaj mniejsza
    D_poprawka=D+c*X
    return licz_cena_se(D_poprawka)


# --- stratyfikacja, przez claude ---
#-----------------------------------------------------------------------------
def losuj_z_warstwy(i, ile, n, m, pierscienie=False):
    """Losuje 'ile' wektorow Z z i-tej z m rownie prawdopodobnych warstw (i = 1, ..., m).

    Dla n = 1 warstwy to przedzialy, dla n > 1 pierscienie.
    pierscienie=True wymusza pierscienie takze dla n = 1.
    """
    U = np.random.uniform(0, 1, ile)
    p = (i - 1 + U) / m
    if n == 1 and not pierscienie:
        return norm.ppf(p).reshape(ile, 1)
    xi = np.random.normal(0, 1, (ile, n))
    kierunek = xi / np.linalg.norm(xi, axis=1, keepdims=True)
    dlugosc = np.sqrt(chi2.ppf(p, n)).reshape(ile, 1)
    return dlugosc * kierunek

def licz_warstwy(liczby_losowan, n, C, pierscienie=False):
    """Cena i SE, gdy z i-tej warstwy pochodzi liczby_losowan[i-1] symulacji."""
    m = len(liczby_losowan)
    ceny, bledy = np.array([
        licz_cena_se(wartosci_opcji(losuj_z_warstwy(i, ile, n, m, pierscienie), C))
        for i, ile in enumerate(liczby_losowan, start=1)
    ]).T
    cena = np.mean(ceny)
    SE = np.sqrt(np.sum(bledy**2)) / m
    return cena, SE

def symulacja_warstwowa_prop(N, n, C, m=10, pierscienie=False):
    """Alokacja proporcjonalna: tyle samo symulacji w kazdej warstwie."""
    return licz_warstwy([N // m] * m, n, C, pierscienie)

def symulacja_warstwowa_opt(N, n, C, m=10, czesc_pilotazu=0.1, minimum=10, pierscienie=False):
    """Alokacja optymalna: wiecej symulacji tam, gdzie wyplaty bardziej sie roznia."""
    # pilotaz: szacujemy odchylenie w kazdej warstwie
    ile_pilotaz = int(N * czesc_pilotazu) // m
    s = np.array([
        np.std(wartosci_opcji(losuj_z_warstwy(i, ile_pilotaz, n, m, pierscienie), C), ddof=1)
        for i in range(1, m + 1)
    ])
    if np.sum(s) == 0:
        s = np.ones(m)
    # pilotaz wliczamy w N; kazda warstwa dostaje co najmniej 'minimum' symulacji
    do_podzialu = N - ile_pilotaz * m - minimum * m
    liczby_losowan = minimum + (do_podzialu * s / np.sum(s)).astype(int)
    return licz_warstwy(liczby_losowan, n, C, pierscienie)
#-------------------------------------------------------------------

#powtarzanie symulacji
def zbierz_symulacje(metoda, N, n, C, M):
    ceny, bledy = np.array([metoda(N, n, C) for _ in range(M)]).T
    return ceny, bledy
def pokrycie(ceny, bledy, cena_dokladna):
    d=np.abs(ceny-cena_dokladna)
    return np.mean(d<1.96*bledy)



#n=1 obie claude
def cena_dokladna_n1(C):
    sigma = np.sqrt(sigma2)
    d1=(-np.log(K/S_0)+r+sigma2/2)/sigma
    d1_C=(-np.log(C/S_0)+r+sigma2/2)/sigma
    return (S_0*(norm.cdf(d1)-norm.cdf(d1_C))
            - K*np.exp(-r)*(norm.cdf(d1-sigma)-norm.cdf(d1_C-sigma)))
def wyplaty_n1(C, punkty=10**6):
    Z = norm.ppf((np.arange(punkty) + 0.5) / punkty)
    return Z, wartosci_opcji(Z.reshape(-1, 1), C)


#stara wersja
# def cena_black_scholes(S,K,r,sigma2):
#     sigma=np.sqrt(sigma2)
#     d1=(np.log(S/K)+r+(sigma2/2))/sigma
#     d2=d1-sigma
#     cena=S*norm.cdf(d1)-K*np.exp(-r)*norm.cdf(d2)
#     return cena #to juz cena dzisiejsza
#
# def powtorz_symulacje(metoda,N,n,C,M):
#     ceny, bledy=np.array([metoda(N, n, C) for _ in range(M)]).T
#     return np.mean(ceny), np.std(ceny, ddof=1), np.mean(bledy)


#test
if __name__ == "__main__":
    np.random.seed(1410)
    N = 10000
    M = 200

    for C in [np.inf, 150, 120]:
        print(f"C={C}: cena dokladna={cena_dokladna_n1(C):.4f}")
        for metoda in [symulacja_cmc_bariera, symulacja_antytetyczna, symulacja_kontrolne,
                       symulacja_warstwowa_prop, symulacja_warstwowa_opt]:
            ceny, bledy = zbierz_symulacje(metoda, N, 1, C, M)
            print(f"  {metoda.__name__}: srednia={np.mean(ceny):.3f}, "
                  f"odchylenie cen={np.std(ceny, ddof=1):.3f}, srednie SE={np.mean(bledy):.3f}")
