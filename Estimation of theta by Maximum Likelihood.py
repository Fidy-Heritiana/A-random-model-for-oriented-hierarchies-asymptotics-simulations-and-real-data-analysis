def f_globale(theta, observations):
    total = 0
    for k, n in observations:
        total += k / theta - sum(1 / (theta + j) for j in range(n))
    return total

# Example of Observations (Number of Blocks K_n, Size n): [(nk1, n1), (k2, n2), ...]
obs = [ (21,75),(12,31),(17,51)] 

a, b = 1e-6, 1000 
for _ in range(100):
    m = (a + b) / 2
    if f_globale(m, obs) > 0:
        a = m
    else:
        b = m

theta_hat = (a + b) / 2
print(theta_hat)
