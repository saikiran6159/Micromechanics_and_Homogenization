import numpy as np
import matplotlib.pyplot as plt
E_mat = 30
v_mat = 0.2
c_mat = 1
E_fib = 380
v_fib = 0.25
tol = 1e-6
max_iter = 1000

def stiffness_matrix(E, v):

    c11 = ((1-v)*E)/((1+v)*(1-(2*v))) 
    c23 = (v *E)/((1+v)*(1-(2*v)))
    c44 = 0.5 * (c11 - c23)

    C_elastic = np.array([
        [c11, c23, c23, 0, 0, 0],
        [c23, c11, c23, 0, 0, 0],
        [c23, c23, c11, 0, 0, 0],
        [0, 0, 0, c44, 0, 0],
        [0, 0, 0, 0, c44, 0],
        [0, 0, 0, 0, 0, c44],
    ])

    return C_elastic
C_mat = stiffness_matrix(E_mat, v_mat)
C_fib = stiffness_matrix(E_fib, v_fib)



def eshelby(E, v):

    A = 8*(1-v)
    s11 = (0.5 + (1/A))
    s12 = (((1+2*v)/A)- (1/4))
    s44 = 1/4
    s13 = v /(2 * (1-v))
    s66 = (((1-(2*v))/A) + (1/4))

    S = np.array([
       [s11, s12, s13, 0, 0, 0],
       [s12, s11, s13, 0, 0, 0],
       [0, 0, 0, 0, 0, 0],
       [0, 0, 0, s44, 0, 0,],
       [0, 0, 0, 0, s44, 0],
       [0, 0, 0, 0, 0, s66],
])
    return S
S_mat = eshelby(E_mat, v_mat)
S_fib = eshelby(E_fib, v_fib)
I = np.eye(6)



c = np.linspace(0.01, 0.99, 100)

#T = np.linalg.inv(I + S_mat @ np.linalg.inv(C_mat) @(C_fib - C_mat))
 
methods = ["mori", "Dilute", "SC", "HS_upper", "HS_lower", "Voigt", "Reuss"]
C11 = {m: [] for m in methods}
C13 = {m: [] for m in methods}
C33 = {m: [] for m in methods}
C44 = {m: [] for m in methods}
C55 = {m: [] for m in methods}


for c_fib in c:
    c_mat = 1 - c_fib

    # mori tanaka method 
    T = np.linalg.inv(I + S_mat @ np.linalg.inv(C_mat) @(C_fib - C_mat))
    A_MT = T @ np.linalg.inv((1 - c_fib) * I +(c_fib * T))    
    C_mori = C_mat + c_fib * (C_fib - C_mat) @ A_MT

    C11["mori"].append(C_mori[0, 0])
    C13["mori"].append(C_mori[0, 2])
    C33["mori"].append(C_mori[2, 2])
    C44["mori"].append(C_mori[3, 3])
    C55["mori"].append(C_mori[4, 4])

    # Dilute
    T = np.linalg.inv(I + S_mat @ np.linalg.inv(C_mat) @(C_fib - C_mat))
    C_Dilute = C_mat + c_fib * (C_fib - C_mat) @ T
    


    C11["Dilute"].append(C_Dilute[0, 0])
    C13["Dilute"].append(C_Dilute[0, 2])
    C33["Dilute"].append(C_Dilute[2, 2])
    C44["Dilute"].append(C_Dilute[3, 3])
    C55["Dilute"].append(C_Dilute[4, 4])

    #Self consistent

    C_SC = C_mori.copy()

    for it in range(max_iter):

        T_SC = np.linalg.inv(I + S_mat @ np.linalg.inv(C_SC) @ (C_fib - C_SC))

        C_new = C_mat + c_fib * (C_fib - C_mat) @ T_SC

        K_SC = (C_new[0, 0] + 2*C_new[0, 1])/3
        K_mori = (C_mori[0, 0] + 2*C_mori[0, 1])/3
        u_SC = C_new[3, 3]
        u_mori = C_mori[3, 3]

        error = np.sqrt(((K_SC - K_mori)**2 + (u_SC - u_mori)**2)/ ((K_SC)**2 + (u_mori)**2))

        if error < tol:
            break
       
        C_SC = C_new.copy()

    C11["SC"].append(C_SC[0, 0])
    C13["SC"].append(C_SC[0, 2]) 
    C33["SC"].append(C_SC[2, 2])
    C44["SC"].append(C_SC[3, 3])
    C55["SC"].append(C_SC[4, 4])

    #Hashin-Shtrikman upper bound

    C_HS_upper = C_fib + (1-c_fib) * np.linalg.inv(np.linalg.inv(C_mat - C_fib) + c_fib * S_fib @ np.linalg.inv(C_fib))

    C11["HS_upper"].append(C_HS_upper[0, 0])
    C13["HS_upper"].append(C_HS_upper[0, 2])
    C33["HS_upper"].append(C_HS_upper[2, 2])
    C44["HS_upper"].append(C_HS_upper[3, 3])
    C55["HS_upper"].append(C_HS_upper[4, 4])

    # Hashin-Shtrikman lower bound

    C_HS_lower = C_mat + c_fib * np.linalg.inv(np.linalg.inv(C_fib - C_mat) + (1 - c_fib) * S_mat @ np.linalg.inv(C_mat) )


    C11["HS_lower"].append(C_HS_lower[0, 0])
    C13["HS_lower"].append(C_HS_lower[0, 2])
    C33["HS_lower"].append(C_HS_lower[2, 2])
    C44["HS_lower"].append(C_HS_lower[3, 3])
    C55["HS_lower"].append(C_HS_lower[4, 4])

    # voigt
    
    C_V = (c_fib * C_fib) + (c_mat * C_mat)

    C11["Voigt"].append(C_V[0, 0])
    C13["Voigt"].append(C_V[0, 2])
    C33["Voigt"].append(C_V[2, 2])
    C44["Voigt"].append(C_V[3, 3])
    C55["Voigt"].append(C_V[4, 4])

    # Reuss
    C_R_inv = (c_fib * np.linalg.inv(C_fib)) + (c_mat * np.linalg.inv(C_mat))

    C_R = np.linalg.inv(C_R_inv)

    C11["Reuss"].append(C_R[0, 0])
    C13["Reuss"].append(C_R[0, 2])
    C33["Reuss"].append(C_R[2, 2])
    C44["Reuss"].append(C_R[3, 3])
    C55["Reuss"].append(C_R[4, 4])



plt.figure(figsize=(7,5))
plt.plot(c, C11["mori"], "o-", label="mori_tanaka", markevery =8)
plt.plot(c, C11["Dilute"], "s--", label= "Dilute", markevery = 8)
plt.plot(c, C11["SC"], "D:", label= "SC", markevery = 8)   
plt.plot(c, C11["HS_upper"], ">--", label= "HS_upper", markevery = 8)
plt.plot(c, C11["HS_lower"], "<:", label= "HS_lower", markevery = 8)
plt.plot(c, C11["Voigt"], "P-.", label= "Voigt", markevery=8 )
plt.plot(c, C11["Reuss"], "*--", label = "Reuss", markevery=8)
plt.xlabel("c_fib")
plt.ylabel("C11_stiffness")
plt.grid()
plt.legend()
plt.show()
 


plt.figure(figsize=(7,5))
plt.plot(c, C13["mori"], "o-", label="mori_tanaka", markevery =8)
plt.plot(c, C13["Dilute"], "s--", label= "Dilute", markevery = 8)   
plt.plot(c, C13["SC"], "D:", label= "SC", markevery = 8)
plt.plot(c, C13["HS_upper"], ">--", label= "HS_upper", markevery = 8)
plt.plot(c, C13["HS_lower"], "<:", label= "HS_lower", markevery = 8)
plt.plot(c, C13["Voigt"], "P-.", label= "Voigt", markevery=8 )
plt.plot(c, C13["Reuss"], "*--", label = "Reuss", markevery=8)
plt.xlabel("volume_fraction c_fib")
plt.ylabel("C13_stiffness[GPa]")
plt.grid()
plt.legend()
plt.show()


plt.figure(figsize=(7,5))
plt.plot(c, C33["mori"], "o-", label="mori_tanaka", markevery =8)
plt.plot(c, C33["Dilute"], "s--", label= "Dilute", markevery = 8)   
plt.plot(c, C33["SC"], "D:", label= "SC", markevery = 8)
plt.plot(c, C33["HS_upper"], ">--", label= "HS_upper", markevery = 8)
plt.plot(c, C33["HS_lower"], "<:", label= "HS_lower", markevery = 8)
plt.plot(c, C33["Voigt"], "P-.", label= "Voigt", markevery=8 )
plt.plot(c, C33["Reuss"], "*--", label = "Reuss", markevery=8)
plt.xlabel("volume_fraction c_fib")
plt.ylabel("C33_stiffness[GPa]")
plt.grid()
plt.legend()
plt.show()


plt.figure(figsize=(7,5))
plt.plot(c, C44["mori"], "o-", label="mori_tanaka", markevery =8)
plt.plot(c, C44["Dilute"], "s--", label= "Dilute", markevery = 8)   
plt.plot(c, C44["SC"], "D:", label= "SC", markevery = 8)
plt.plot(c, C44["HS_upper"], ">--", label= "HS_upper", markevery = 8)
plt.plot(c, C44["HS_lower"], "<:", label= "HS_lower", markevery = 8)
plt.plot(c, C44["Voigt"], "P-.", label= "Voigt", markevery=8 )
plt.plot(c, C44["Reuss"], "*--", label = "Reuss", markevery=8)
plt.xlabel("volume_fraction c_fib")
plt.ylabel("C44_stiffness[GPa]")
plt.grid()
plt.legend()
plt.show()


plt.figure(figsize=(7,5))
plt.plot(c, C55["mori"], "o-", label="mori_tanaka", markevery =8)
plt.plot(c, C55["Dilute"], "s--", label= "Dilute", markevery = 8)   
plt.plot(c, C55["SC"], "D:", label= "SC", markevery = 8)
plt.plot(c, C55["HS_upper"], ">--", label= "HS_upper", markevery = 8)
plt.plot(c, C55["HS_lower"], "<:", label= "HS_lower", markevery = 8)
plt.plot(c, C55["Voigt"], "P-.", label= "Voigt", markevery=8 )
plt.plot(c, C55["Reuss"], "*--", label = "Reuss", markevery=8)
plt.xlabel("volume_fraction c_fib")
plt.ylabel("C55_stiffness[GPa]")
plt.grid()
plt.legend()
plt.show()

