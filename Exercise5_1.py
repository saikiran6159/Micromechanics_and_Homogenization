import numpy as np

k_mat = 2.5
u_mat = 1.15
k_inc = 44
u_inc = 30

c_inc = 0.4

tol = 1e-5
K = 4.814
U = 2.564
i = 0

error = 1
while error > tol:
    K_new = k_mat + c_inc * (k_inc - k_mat) * ((3*K + 4*U) / (3*k_inc + 4*U))
    U_new = u_mat + c_inc * (u_inc - u_mat) * ((15*K*U + 20*U**2) / (9*K*U + 8*U**2 + 6*u_inc*K + 12*u_inc*U))
    
    # CORRECTED ERROR CALCULATION - ADDED PARENTHESES
    error = np.sqrt(((K_new - K)**2 + (U_new - U)**2) / (K_new**2 + U_new**2))
    
    K = K_new
    U = U_new
    i += 1 

print(f"Number of iterations: {i}")
print(f"K_SC = {K:.6f} GPa")
print(f"U_SC = {U:.6f} GPa")
print(f"Final error = {error:.10f}")
