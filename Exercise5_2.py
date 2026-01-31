import numpy as np

E_mat = 30
v_mat = 0.2

E_fib = 380
v_fib = 0.25
c_fib = 0.6

def stiffness_matrix(E, v):

    c11 = ((1-v)*E)/((1+v)*(1-(2*v))) 
    c23 = (v *E)/((1+v)*(1-(2*v)))
    c44 = 0.5 * (c11 - c23)

    C = np.array([
        [c11, c23, c23, 0, 0, 0],
        [c23, c11, c23, 0, 0, 0],
        [c23, c23, c11, 0, 0, 0],
        [0, 0, 0, c44, 0, 0],
        [0, 0, 0, 0, c44, 0],
        [0, 0, 0, 0, 0, c44],
    ])

    return C
C_mat = stiffness_matrix(E_mat, v_mat)
C_fib = stiffness_matrix(E_fib, v_fib)




A = 8*(1-v_mat)
s11 = (0.5 + (1/A))
s12 = (((1+2*v_mat)/A)- (1/4))
s44 = 1/4
s13 = v_mat /(2 * (1-v_mat))
s66 = (((1-(2*v_mat))/A) + (1/4))

S = np.array([
    [s11, s12, s13, 0, 0, 0],
    [s12, s11, s13, 0, 0, 0],
    [0, 0, 0, 0, 0, 0],
    [0, 0, 0, s44, 0, 0,],
    [0, 0, 0, 0, s44, 0],
    [0, 0, 0, 0, 0, s66],
])

I = np.eye(6)

C_mat_inv = np.linalg.inv(C_mat)



T = np.linalg.inv(I + S @ C_mat_inv @(C_fib - C_mat))
A_MT = T @ np.linalg.inv((1 - c_fib) * I +(c_fib * T))    
C_stiffness = C_mat + c_fib * (C_fib - C_mat) @ A_MT


print(" C matrix")
for i in range(6):
    for j in range(6):
        print(f"{C_stiffness[i,j]: 10.4f}", end = " ")
    print()   



#np.set_printoptions(precision=4, suppress=True, linewidth=100)
#print("C =")
#print(C)         