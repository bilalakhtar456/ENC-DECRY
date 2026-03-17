import numpy as np
from PIL import Image
import os

# ================= SECURE CHAOTIC KEY =================
KEY1 = 0.723456789
KEY2 = 0.912345678

# ================= SAFE CHAOTIC GENERATOR =================
def logistic_map(seed, size):
    x = seed
    out = np.empty(size, dtype=np.uint8)

    for i in range(size):
        # Prevent float explosion
        if x <= 0 or x >= 1 or np.isnan(x) or np.isinf(x):
            x = seed

        x = 3.9999 * x * (1 - x)
        out[i] = int(x * 256) & 0xFF

    return out

# ================= OPEN FILE =================
def open_file(path):
    try:
        os.startfile(path)
    except:
        pass

# ================= ENCRYPT =================
def encrypt_image(img_path):
    img = Image.open(img_path).convert("RGB")
    data = np.array(img, dtype=np.uint8)

    shape = data.shape
    flat = data.flatten()
    n = flat.size

    chaos = logistic_map(KEY1, n)
    perm_key = logistic_map(KEY2, n)

    perm = np.argsort(perm_key)

    # Shuffle
    shuffled = flat[perm]

    # XOR diffusion
    encrypted = np.zeros(n, dtype=np.uint8)
    encrypted[0] = shuffled[0] ^ chaos[0]
    for i in range(1, n):
        encrypted[i] = shuffled[i] ^ encrypted[i - 1] ^ chaos[i]

    encrypted_img = encrypted.reshape(shape)

    folder = os.path.dirname(img_path)
    enc_path = os.path.join(folder, "encrypted.png")

    Image.fromarray(encrypted_img).save(enc_path)

    print("Encrypted image saved:", enc_path)
    open_file(enc_path)

    return enc_path, perm, shape

# ================= DECRYPT =================
def decrypt_image(enc_path, perm, shape):
    img = Image.open(enc_path).convert("RGB")
    C = np.array(img, dtype=np.uint8).flatten()
    n = C.size

    chaos = logistic_map(KEY1, n)

    # Reverse XOR
    B = np.zeros(n, dtype=np.uint8)
    B[0] = C[0] ^ chaos[0]
    for i in range(1, n):
        B[i] = C[i] ^ C[i - 1] ^ chaos[i]

    # Reverse permutation
    inv = np.zeros_like(perm)
    inv[perm] = np.arange(n)
    decrypted = B[inv]

    final = decrypted.reshape(shape)

    folder = os.path.dirname(enc_path)
    dec_path = os.path.join(folder, "decrypted.png")

    Image.fromarray(final).save(dec_path)

    print("Decrypted image saved:", dec_path)
    open_file(dec_path)

# ================= MAIN =================
if __name__ == "__main__":
    img_path = input("Enter image path: ").strip()

    enc_path, perm, shape = encrypt_image(img_path)

    choice = input("Decrypt image now? (yes/no): ").lower()
    if choice == "yes":
        decrypt_image(enc_path, perm, shape)
