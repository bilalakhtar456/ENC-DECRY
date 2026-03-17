import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
from scipy.integrate import solve_ivp
from PIL import Image
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras import Input
from sklearn.preprocessing import MinMaxScaler

# =====================================================
# 1️⃣ 4D CHAOTIC SYSTEM (RK45)
# =====================================================

def chaotic_system(t, state):
    a, b, c, d = 10, 8/3, 28, -1
    x, y, z, w = state
    return [
        a*(y-x)+w,
        c*x - y - x*z,
        x*y - b*z,
        -y*z + d*w
    ]

def generate_chaos(K, n):
    sol = solve_ivp(
        chaotic_system,
        [0, 50],
        K,
        t_eval=np.linspace(0, 50, n),
        method='RK45'
    )
    return sol.y

# =====================================================
# 2️⃣ LSTM MODEL (WARNING FREE)
# =====================================================

def build_lstm():
    model = Sequential([
        Input(shape=(1,1)),
        LSTM(32, return_sequences=True),
        LSTM(32),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    return model

def lstm_predict(sequence):
    scaler = MinMaxScaler()
    seq_scaled = scaler.fit_transform(sequence.reshape(-1,1))

    X = seq_scaled[:-1]
    y = seq_scaled[1:]

    X = X.reshape((X.shape[0],1,1))

    model = build_lstm()

    # 🔥 Train only first 5000 samples for speed
    limit = min(5000, X.shape[0])
    model.fit(X[:limit], y[:limit], epochs=2, batch_size=128, verbose=0)

    pred = model.predict(X, verbose=0)
    pred = scaler.inverse_transform(pred)

    return pred.flatten()

# =====================================================
# 3️⃣ CUSTOM LARGEST LYAPUNOV EXPONENT
# =====================================================

def largest_lyapunov(sequence):
    sequence = np.array(sequence)
    n = len(sequence)

    eps = 1e-8
    d0 = abs(sequence[1] - sequence[0]) + eps

    sum_log = 0
    count = 0

    for i in range(n - 1):
        d1 = abs(sequence[i+1] - sequence[i]) + eps
        sum_log += np.log(abs(d1 / d0))
        count += 1
        d0 = d1

    return sum_log / count

def validate_chaos(sequence):
    lle = largest_lyapunov(sequence)
    print("LLE value:", lle)
    return lle > 0

# =====================================================
# 4️⃣ PSEUDORANDOM MATRIX GENERATION
# =====================================================

def generate_matrices(xp, yp, z, w, x, MN):
    X = ((np.abs(xp)%1)*1e14).astype(np.int64)%256
    Y = ((np.abs(yp)%1)*1e14).astype(np.int64)%256
    Z = ((np.abs(z)%1)*1e14).astype(np.int64)%256
    W = ((np.abs(w)%1)*1e14).astype(np.int64)%256
    U = ((np.abs(x)%1)*1e14).astype(np.int64)%MN

    return (
        X.astype(np.uint8),
        Y.astype(np.uint8),
        Z.astype(np.uint8),
        W.astype(np.uint8),
        U
    )

# =====================================================
# 5️⃣ IMAGE ENCRYPTION
# =====================================================

def encrypt_image(path, K):

    img = Image.open(path).convert("RGB")
    data = np.array(img)
    M, N, C = data.shape
    MN = M * N * C

    print("Generating chaotic sequences...")
    x, y, z, w = generate_chaos(K, MN)

    print("Running LSTM predictions...")
    xp = lstm_predict(x)
    yp = lstm_predict(y)

    print("Validating chaos...")
    if not validate_chaos(xp):
        print("⚠ Predicted sequence not chaotic. Try different key.")
        return

    X, Y, Z, W, U = generate_matrices(xp, yp, z, w, x, MN)

    # ===== Shuffling =====
    P = data.flatten()
    O = np.argsort(U)
    A = P[O]

    # ===== Forward Diffusion =====
    B = np.zeros(MN, dtype=np.uint8)
    for i in range(MN):
        if i == 0:
            B[i] = A[i] ^ Z[i] ^ W[i]
        elif i % 2 == 1:
            B[i] = A[i] ^ B[i-1] ^ X[i]
        else:
            B[i] = A[i] ^ B[i-1] ^ Y[i]

    # ===== Backward Diffusion =====
    Cc = np.zeros(MN, dtype=np.uint8)
    for i in range(MN):
        if i == 0:
            Cc[i] = B[i] ^ X[i] ^ Y[i]
        elif i % 2 == 1:
            Cc[i] = B[i] ^ Cc[i-1] ^ Z[i]
        else:
            Cc[i] = B[i] ^ Cc[i-1] ^ Y[i]

    encrypted = Cc.reshape((M, N, C))

    folder = os.path.dirname(path)
    save_path = os.path.join(folder, "encrypted.png")
    Image.fromarray(encrypted).save(save_path)

    print("✅ Encrypted image saved at:", save_path)

# =====================================================
# MAIN
# =====================================================

if __name__ == "__main__":
    path = input("Enter image path: ")
    K = [0.1, 0.2, 0.3, 0.4]
    encrypt_image(path, K)