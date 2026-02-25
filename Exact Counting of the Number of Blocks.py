import math

def EK_n_fast(n, theta):
    # Coefficients b_k
    b = [0.0] * (n+1)
    for k in range(1, n+1):
        b[k] = 1.0 / math.comb(2*k - 2, k - 1)

    # Coefficients h_k of H(z)
    h = [0.0] * (n+1)
    h[0] = 1.0

    for m in range(1, n+1):
        s = 0.0
        for k in range(1, m+1):
            s += k * b[k] * h[m-k]
        h[m] = theta * s / m

    # Coefficients of B(z)H(z)
    BH_n = sum(b[k] * h[n-k] for k in range(1, n+1))

    return theta * BH_n / h[n]
    
theta = 8.401173126799346
#print(EK_n_fast(75, theta))
for n in range(76):
    print(f"n={n:2d}  E[K_n]={EK_n_fast(n, theta):.6f}")
