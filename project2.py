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
    return sol.y  # returns x, y, z, w sequences

# ================= MATRICES =================
def make_matrices(x, y, z, w, xt, MN):
    X = (np.abs(x) % 1 * 1e14).astype(np.int64) % 256
    Y = (np.abs(y) % 1 * 1e14).astype(np.int64) % 256
    Z = (np.abs(z) % 1 * 1e14).astype(np.int64) % 256
    W = (np.abs(w) % 1 * 1e14).astype(np.int64) % 256
    U = (np.abs(xt) % 1 * 1e14).astype(np.int64) % MN
    return X, Y, Z, W, U

# ================= ENCRYPT =================
def encrypt(img_array, K):
    M, N, C = img_array.shape
    MN = M * N * C

    # Flatten the image
    P = img_array.flatten()

    # Chaotic sequences
    x, y, z, w = generate_chaos(K, MN)
    K1 = [x[1], y[1], z[1], w[1]]
    xt, _, _, _ = generate_chaos(K1, MN)

    # Generate matrices
    X, Y, Z, W, U = make_matrices(x, y, z, w, xt, MN)

    # Shuffle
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
    C_arr = np.zeros(MN, dtype=np.uint8)
    for i in range(MN):
        if i == 0:
            C_arr[i] = B[i] ^ X[i] ^ Y[i]
        elif i % 2 == 1:
            C_arr[i] = B[i] ^ C_arr[i-1] ^ Z[i]
        else:
            C_arr[i] = B[i] ^ C_arr[i-1] ^ Y[i]

    # Save encrypted as TXT
    np.savetxt("encrypted.txt", C_arr, fmt="%d", delimiter=",")
    return C_arr.reshape(M, N, C), (M, N, C), O, X, Y, Z, W

# ================= DECRYPT =================
def decrypt(C_arr, shape, O, X, Y, Z, W):
    MN = np.prod(shape)
    C_flat = C_arr.flatten()

    # Reverse backward diffusion
    B = np.zeros(MN, dtype=np.uint8)
    for i in range(MN-1, -1, -1):
        if i == 0:
            B[i] = C_flat[i] ^ X[i] ^ Y[i]
        elif i % 2 == 1:
            B[i] = C_flat[i] ^ C_flat[i-1] ^ Z[i]
        else:
            B[i] = C_flat[i] ^ C_flat[i-1] ^ Y[i]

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
    K = [0.1, 0.2, 0.3, 0.4]
    path = input("Enter image path: ").strip()

    # Load original image
    orig_img = Image.open(path)
    if orig_img.mode != "RGB":
        orig_img = orig_img.convert("RGB")  # force 3 channels
    img_array = np.array(orig_img)

    # Encrypt
    encrypted_img, shape, O, X, Y, Z, W = encrypt(img_array, K)
    print("Encrypted saved as 'encrypted.txt'")

    # Ask user if they want to decrypt
    choice = input("Do you want to decrypt the image? (y/n): ").strip().lower()
    if choice in ["y", "yes"]:
        decrypted_img = decrypt(encrypted_img, shape, O, X, Y, Z, W)
        Image.fromarray(decrypted_img).save("decrypted.png")
        print("Decrypted saved as 'decrypted.png'")

        # Check match
        print("Match:", np.array_equal(img_array, decrypted_img))
    else:
        print("Decryption skipped.")
