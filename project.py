import numpy as np
from scipy.integrate import solve_ivp
from PIL import Image
import os

# ================= CHAOTIC SYSTEM =================
a, b, c, d = 10, 8/3, 28, -1

def chaotic(t, s):
    x, y, z, w = s
    return [
        a*(y-x)+w,
        c*x-y-x*z,
        x*y-b*z,
        -y*z+d*w
    ]

def generate_chaos(K, n):
    # Solve Lorenz-hyperchaotic system
    sol = solve_ivp(chaotic, [0, 50], K, t_eval=np.linspace(0, 50, n))
    return sol.y  # returns x, y, z, w sequences

# ================= MATRICES =================
def make_matrices(x, y, z, w, xt, MN):
    X = (np.abs(x) % 1 * 1e14).astype(int) % 256
    Y = (np.abs(y) % 1 * 1e14).astype(int) % 256
    Z = (np.abs(z) % 1 * 1e14).astype(int) % 256
    W = (np.abs(w) % 1 * 1e14).astype(int) % 256
    U = (np.abs(xt) % 1 * 1e14).astype(int) % MN
    return X, Y, Z, W, U

# ================= ENCRYPT =================
def encrypt(path, K):
    img = np.array(Image.open(path).convert("L"))
    M, N = img.shape
    MN = M * N

    L = MN  # Number of chaotic points = number of pixels

    x, y, z, w = generate_chaos(K, L)
    K1 = [x[1], y[1], z[1], w[1]]
    xt, _, _, _ = generate_chaos(K1, L)

    X, Y, Z, W, U = make_matrices(x, y, z, w, xt, MN)

    P = img.flatten()
    O = np.argsort(U)
    A = P[O]

    # Forward diffusion
    B = np.zeros(MN, dtype=np.uint8)
    for i in range(MN):
        if i == 0:
            B[i] = A[i] ^ Z[i] ^ W[i]
        elif i % 2 == 1:
            B[i] = A[i] ^ B[i-1] ^ X[i]
        else:
            B[i] = A[i] ^ B[i-1] ^ Y[i]

    # Backward diffusion
    C = np.zeros(MN, dtype=np.uint8)
    for i in range(MN):
        if i == 0:
            C[i] = B[i] ^ X[i] ^ Y[i]
        elif i % 2 == 1:
            C[i] = B[i] ^ C[i-1] ^ Z[i]
        else:
            C[i] = B[i] ^ C[i-1] ^ Y[i]

    return C.reshape(M, N), (M, N), O, X, Y, Z, W

# ================= DECRYPT =================
def decrypt(C, shape, O, X, Y, Z, W):
    MN = C.size
    C = C.flatten()

    # Reverse backward diffusion
    B = np.zeros(MN, dtype=np.uint8)
    for i in range(MN-1, -1, -1):
        if i == 0:
            B[i] = C[i] ^ X[i] ^ Y[i]
        elif i % 2 == 1:
            B[i] = C[i] ^ C[i-1] ^ Z[i]
        else:
            B[i] = C[i] ^ C[i-1] ^ Y[i]

    # Reverse forward diffusion
    A = np.zeros(MN, dtype=np.uint8)
    for i in range(MN-1, -1, -1):
        if i == 0:
            A[i] = B[i] ^ Z[i] ^ W[i]
        elif i % 2 == 1:
            A[i] = B[i] ^ B[i-1] ^ X[i]
        else:
            A[i] = B[i] ^ B[i-1] ^ Y[i]

    # Inverse shuffle
    invO = np.zeros_like(O)
    invO[O] = np.arange(MN)
    P = A[invO]

    return P.reshape(shape)

# ================= MAIN =================
if __name__ == "__main__":
    K = [0.1, 0.2, 0.3, 0.4]  # Key
    path = input("Enter image path: ")

    # Encrypt
    C, shape, O, X, Y, Z, W = encrypt(path, K)
    Image.fromarray(C).save("encrypted.png")
    print("Encrypted saved")

    # Decrypt
    D = decrypt(C, shape, O, X, Y, Z, W)
    Image.fromarray(D).save("decrypted.png")
    print("Decrypted saved")

    # Check match
    orig = np.array(Image.open(path).convert("L"))
    print("Match:", np.array_equal(orig, D))
