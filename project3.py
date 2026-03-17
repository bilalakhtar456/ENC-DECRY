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
        c*x - y - x*z,
        x*y - b*z,
        -y*z + d*w
    ]

def generate_chaos(K, n):
    sol = solve_ivp(chaotic, [0, 50], K, t_eval=np.linspace(0, 50, n))
    return sol.y  # x, y, z, w

# ================= MATRICES =================
def make_matrices(x, y, z, w, xt, MN):
    X = ((np.abs(x) % 1) * 1e14).astype(np.int64) % 256
    Y = ((np.abs(y) % 1) * 1e14).astype(np.int64) % 256
    Z = ((np.abs(z) % 1) * 1e14).astype(np.int64) % 256
    W = ((np.abs(w) % 1) * 1e14).astype(np.int64) % 256
    U = ((np.abs(xt) % 1) * 1e14).astype(np.int64) % MN

    return (
        X.astype(np.uint8),
        Y.astype(np.uint8),
        Z.astype(np.uint8),
        W.astype(np.uint8),
        U
    )

# ================= ENCRYPT =================
def encrypt(path, K):
    img = Image.open(path).convert("RGB")
    img = np.array(img)

    M, N, C = img.shape
    MN = M * N * C
    P = img.flatten()

    x, y, z, w = generate_chaos(K, MN)
    K1 = [x[1], y[1], z[1], w[1]]
    xt, _, _, _ = generate_chaos(K1, MN)

    X, Y, Z, W, U = make_matrices(x, y, z, w, xt, MN)

    O = np.argsort(U)
    A = P[O]

    B = np.zeros(MN, dtype=np.uint8)
    for i in range(MN):
        if i == 0:
            B[i] = A[i] ^ Z[i] ^ W[i]
        elif i % 2 == 1:
            B[i] = A[i] ^ B[i-1] ^ X[i]
        else:
            B[i] = A[i] ^ B[i-1] ^ Y[i]

    Cc = np.zeros(MN, dtype=np.uint8)
    for i in range(MN):
        if i == 0:
            Cc[i] = B[i] ^ X[i] ^ Y[i]
        elif i % 2 == 1:
            Cc[i] = B[i] ^ Cc[i-1] ^ Z[i]
        else:
            Cc[i] = B[i] ^ Cc[i-1] ^ Y[i]

    encrypted = Cc.reshape((M, N, C))
    return encrypted, (M, N, C), O, X, Y, Z, W

# ================= DECRYPT =================
def decrypt(C, shape, O, X, Y, Z, W):
    MN = np.prod(shape)
    C = C.flatten()

    B = np.zeros(MN, dtype=np.uint8)
    for i in range(MN-1, -1, -1):
        if i == 0:
            B[i] = C[i] ^ X[i] ^ Y[i]
        elif i % 2 == 1:
            B[i] = C[i] ^ C[i-1] ^ Z[i]
        else:
            B[i] = C[i] ^ C[i-1] ^ Y[i]

    A = np.zeros(MN, dtype=np.uint8)
    for i in range(MN-1, -1, -1):
        if i == 0:
            A[i] = B[i] ^ Z[i] ^ W[i]
        elif i % 2 == 1:
            A[i] = B[i] ^ B[i-1] ^ X[i]
        else:
            A[i] = B[i] ^ B[i-1] ^ Y[i]

    invO = np.zeros_like(O)
    invO[O] = np.arange(MN)
    P = A[invO]

    return P.reshape(shape)

# ================= MAIN =================
if __name__ == "__main__":
    K = [0.1, 0.2, 0.3, 0.4]
    path = input("Enter image path: ").strip()

    # Encrypt
    C, shape, O, X, Y, Z, W = encrypt(path, K)
    Image.fromarray(C).save("encrypted.png")
    print("Encrypted saved as encrypted.png")
    os.startfile("encrypted.png")

    # Ask before decrypt
    choice = input("Do you want to decrypt? (y/n): ").lower()
    if choice == "y":
        D = decrypt(C, shape, O, X, Y, Z, W)
        Image.fromarray(D).save("decrypted.png")
        print("Decrypted saved as decrypted.png")
        os.startfile("decrypted.png")

        orig = np.array(Image.open(path).convert("RGB"))
        print("Match:", np.array_equal(orig, D))
