"""ISE 521 • Konu 05. Vize defterinden uyarlanan NumPy deneyleri."""

import csv
import math
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["pdf.fonttype"] = 42

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)


def save_plot(name):
    """Bölüm IV • Vektörel çıktı ve sabit PDF üst bilgisi."""
    plt.savefig(OUT / (name + ".pdf"), metadata={"CreationDate": None})
    plt.close()


def table(name, rows):
    """Bölüm IV • Sonuçları yuvarlamadan arşivle."""
    with (OUT / (name + ".csv")).open(
        "w", newline="", encoding="utf8"
    ) as stream:
        csv.writer(stream).writerows(rows)


# 1. Kütüphaneler ve Aktivasyon Fonksiyonları
np.set_printoptions(precision=6, suppress=True)
print("NumPy:", np.__version__)
print("Hazır: CPU üzerinde çalışır; autograd kullanılmaz.")

# 1.1. Aktivasyonların hesabı


def sigmoid(z):
    """Tablo I • Kararlı sigmoid."""
    return np.exp(-np.logaddexp(0.0, -z))


def normal_cdf(z):
    """Tablo I • Standart normal birikimli dağılımı."""
    return 0.5 * (1 + np.vectorize(math.erf, otypes=[float])(z / np.sqrt(2)))


def activate(z, kind):
    """Tablo I • Aktivasyon seçimi."""
    if kind == "sigmoid":
        return sigmoid(z)
    if kind == "tanh":
        return np.tanh(z)
    if kind == "relu":
        return np.maximum(0, z)
    if kind == "gelu":
        return z * normal_cdf(z)
    raise ValueError(kind)


def derivative(z, a, kind):
    """Tablo I • Yerel türevler, ReLU için sıfırda 0 seçimi."""
    if kind == "sigmoid":
        return a * (1 - a)
    if kind == "tanh":
        return 1 - a * a
    if kind == "relu":
        return (z > 0).astype(float)
    if kind == "gelu":
        return normal_cdf(z) + z * np.exp(-z * z / 2) / np.sqrt(2 * np.pi)
    raise ValueError(kind)


# 1.2. Fonksiyon ve türev grafikleri
z = np.linspace(-6, 6, 401)
fig, axes = plt.subplots(2, 2, figsize=(11, 6.5))
for ax, kind in zip(axes.flat, ["sigmoid", "tanh", "relu", "gelu"]):
    a = activate(z, kind)
    ax.plot(z, a, label="Aktivasyon f(z)")
    ax.plot(z, derivative(z, a, kind), "--", label="Yerel türev f′(z)")
    ax.axhline(0, color="gray", lw=0.7)
    ax.axvline(0, color="gray", lw=0.7)
    ax.set(title=kind.upper(), xlabel="Net girdi z")
    ax.grid(alpha=0.2)
    ax.legend()
fig.tight_layout()
save_plot("activation")

# 2. İleri Yayılım ve Kayıp


def forward(X, W, b, hidden="sigmoid"):
    """Denklem (2) • İleri geçiş, sütun başına bir örnek."""
    A, Z = ([X], [])
    for i, (w, bias) in enumerate(zip(W, b)):
        Z.append(w @ A[-1] + bias)
        A.append(activate(Z[-1], "sigmoid" if i == len(W) - 1 else hidden))
    return (A, Z)


def loss(A, Y):
    """Denklem (3) • Örnek başına ortalama yarım kare hata."""
    return float(np.sum((A - Y) ** 2) / (2 * Y.shape[1]))


# 2.1. İki Girdili, İki Gizli Nöronlu, Tek Çıktılı Örnek


def example_network():
    """Denklem (13) • Tek örneklik 2–2–1 ağ."""
    X = np.array([[1.0], [0.0]])
    Y = np.array([[1.0]])
    W = [np.array([[0.2, -0.3], [0.4, 0.1]]), np.array([[0.5, -0.4]])]
    b = [np.array([[0.1], [-0.2]]), np.array([[0.1]])]
    return (X, Y, W, b)


X, Y, W, b = example_network()
A, Z = forward(X, W, b)
for i in range(len(W)):
    print(f"Katman {i + 1}: W = {W[i].shape}, b = {b[i].shape}")
    print("Net girdi Z:", Z[i].ravel())
    print("Aktivasyon A:", A[i + 1].ravel(), "\n")
print("Hedef:", Y.item())
print(f"Tahmin: {A[-1].item():.8f}")
print(f"Kayıp: {loss(A[-1], Y):.8f}")

# 3. Analitik Geriye Yayılım


def backward(A, Z, W, Y, hidden="sigmoid"):
    """Denklem (5–8) • Zincir kuralı ve parametre gradyanları."""
    B = Y.shape[1]
    dW, db, Delta = ([None] * len(W), [None] * len(W), [None] * len(W))
    d = (A[-1] - Y) * derivative(Z[-1], A[-1], "sigmoid")
    for i in range(len(W) - 1, -1, -1):
        Delta[i] = d
        dW[i] = d @ A[i].T / B
        db[i] = d.mean(axis=1, keepdims=True)
        if i > 0:
            d = W[i].T @ d * derivative(Z[i - 1], A[i], hidden)
    return (dW, db, Delta)


# 3.1. Jakobiyen ve Boyutlar
X, Y, W, b = example_network()
A, Z = forward(X, W, b)
for i in range(len(W)):
    J = np.diag(derivative(Z[i], A[i + 1], "sigmoid").ravel()) @ W[i]
    print(f"Katman {i + 1} Jakobiyeni: {J.shape}, transpozu: {J.T.shape}")
    print(J, "\n")
dW, db, Delta = backward(A, Z, W, Y)
for i in reversed(range(len(W))):
    print(f"Katman {i + 1} delta: {Delta[i].ravel()}")
    print("Ağırlık gradyanı dW:\n", dW[i])
    print("Bias gradyanı db:", db[i].ravel(), "\n")

# 4. Tek Öğrenme Adımı ve Hata Tensörleri


def update(W, b, dW, db, lr):
    """Denklem (9) • Eş zamanlı gradyan inişi."""
    return (
        [w - lr * g for w, g in zip(W, dW)],
        [v - lr * g for v, g in zip(b, db)],
    )


X, Y, W, b = example_network()
A, Z = forward(X, W, b)
dW, db, Delta = backward(A, Z, W, Y)
lr = 0.5
W_new, b_new = update(W, b, dW, db, lr)
A_new, _ = forward(X, W_new, b_new)
print(f"Önceki tahmin: {A[-1].item():.8f}")
print(f"Yeni tahmin:   {A_new[-1].item():.8f}")
print(f"Önceki kayıp: {loss(A[-1], Y):.8f}")
print(f"Yeni kayıp:   {loss(A_new[-1], Y):.8f}")

# 4.1. İki Eğitim Örneğiyle Hata Tensörleri
_, _, W_batch, b_batch = example_network()
X_batch = np.array([[1.0, 1.0], [0.0, 1.0]])
Y_batch = np.array([[1.0, 0.0]])
A_batch, Z_batch = forward(X_batch, W_batch, b_batch)
dW_batch, db_batch, D_batch = backward(A_batch, Z_batch, W_batch, Y_batch)
print("Sütunlar: örnek 1 (1,0) | örnek 2 (1,1)")
for i in reversed(range(len(W_batch))):
    print(f"Katman {i + 1}: delta boyutu {D_batch[i].shape}")
    print(D_batch[i], "\n")
print("Gizli katmanın ağırlık gradyanı, örnek ortalaması:")
print(dW_batch[0])

# 5. Sayısal Gradyan Kontrolü (Gradient Checking)


def gradient_check(X, Y, W, b, hidden="sigmoid", eps=1e-05):
    """Denklem (11–12) • Merkezi farkla parametre denetimi."""
    A, Z = forward(X, W, b, hidden)
    dW, db, _ = backward(A, Z, W, Y, hidden)
    analytic, numeric = ([], [])
    for params, grads in ((W, dW), (b, db)):
        for p, g in zip(params, grads):
            for idx in np.ndindex(p.shape):
                old = p[idx]
                p[idx] = old + eps
                plus = loss(forward(X, W, b, hidden)[0][-1], Y)
                p[idx] = old - eps
                minus = loss(forward(X, W, b, hidden)[0][-1], Y)
                p[idx] = old
                analytic.append(g[idx])
                numeric.append((plus - minus) / (2 * eps))
    a, n = (np.array(analytic), np.array(numeric))
    return (
        np.max(np.abs(a - n)),
        np.linalg.norm(a - n)
        / (np.linalg.norm(a) + np.linalg.norm(n) + 1e-15),
    )


# 5.1. Dört Aktivasyonun Kontrolü
checks = [("activation", "max_abs", "relative")]
X_xor = np.array([[0, 0, 1, 1], [0, 1, 0, 1]], dtype=float)
Y_xor = np.array([[0, 1, 1, 0]], dtype=float)
rng = np.random.default_rng(0)
W_check = [rng.normal(size=(2, 2)), rng.normal(size=(1, 2))]
b_check = [np.full((2, 1), 0.13), np.full((1, 1), 0.13)]
_, Z_check = forward(X_xor, W_check, b_check, "relu")
print(
    "ReLU gizli net girdilerinin sıfıra minimum uzaklığı:",
    np.min(np.abs(Z_check[0])),
)
print(f"{'Aktivasyon':<12} {'Maks. mutlak fark':>21} {'Bağıl fark':>17}")
for kind in ["sigmoid", "tanh", "relu", "gelu"]:
    absolute, relative = gradient_check(X_xor, Y_xor, W_check, b_check, kind)
    print(f"{kind:<12} {absolute:>21.3e} {relative:>17.3e}")
    checks.append((kind, absolute, relative))
    assert relative < 1e-07
table("check", checks)

# 6. XOR Probleminin Öğrenilmesi
rng = np.random.default_rng(0)
W_xor = [rng.normal(size=(2, 2)), rng.normal(size=(1, 2))]
b_xor = [np.zeros((2, 1)), np.zeros((1, 1))]
history = []
epochs = 10000
for epoch in range(epochs):
    A, Z = forward(X_xor, W_xor, b_xor)
    history.append(loss(A[-1], Y_xor))
    dW, db, _ = backward(A, Z, W_xor, Y_xor)
    W_xor, b_xor = update(W_xor, b_xor, dW, db, lr=1.0)
pred = forward(X_xor, W_xor, b_xor)[0][-1]
classes = (pred > 0.5).astype(int)
print("Girdi  Hedef  Tahmin    Sınıf")
for x, y, p, cls in zip(X_xor.T, Y_xor.ravel(), pred.ravel(), classes.ravel()):
    print(f"{tuple(x.astype(int))}    {int(y)}    {p:.6f}    {cls}")
print(f"Son kayıp: {loss(pred, Y_xor):.9f}")
print(f"Eğitim doğruluğu: %{100 * np.mean(classes == Y_xor):.0f}")
plt.figure(figsize=(4.25, 2.25))
plt.plot(np.arange(epochs + 1), history + [loss(pred, Y_xor)])
plt.xlabel("Güncelleme sayısı")
plt.ylabel("Ortalama kayıp (L)")

plt.grid(alpha=0.2)
plt.tight_layout(pad=0.85)
save_plot("xor")
assert np.all(classes == Y_xor)
table("xor", [("step", "loss"), *enumerate(history + [loss(pred, Y_xor)])])


# IV. Her derinlikte veri, ağırlık yönleri ve çıktı katmanı ortaktır.
depths = [2, 4, 8, 12]
cases = ["Sigmoid", "ReLU", "ReLU-He"]
raw = [("depth", "seed", "case", "layer", "norm")]
summary = [("depth", "case", "q25", "median", "q75", "output", "ratio")]
paired_rows = [("depth", "q25", "median", "q75", "above_one")]
profiles = {}
scale_checks = [("depth", "seed", "fixed_ratio", "actual_ratio")]
for depth in depths:
    values = {name: [] for name in cases}
    for seed in range(20):
        r = np.random.default_rng(seed)
        x = r.normal(size=(16, 32))
        y = r.integers(0, 2, size=(1, 32)).astype(float)
        base = [r.normal(size=(16, 16)) / 4 for _ in range(depth)]
        out = r.normal(size=(1, 16)) / 4
        for name in cases:
            scale = np.sqrt(2) if name == "ReLU-He" else 1
            weights = [scale * w for w in base] + [out]
            biases = [np.zeros((w.shape[0], 1)) for w in weights]
            kind = "sigmoid" if name == "Sigmoid" else "relu"
            a, z = forward(x, weights, biases, kind)
            grads, _, signals = backward(a, z, weights, y, kind)
            if name == "ReLU":
                unscaled = grads[0]
                original_signal = signals[-1]
                reference = z
            if name == "ReLU-He":
                # Denklem (18). Ölçek ve etkinlik maskelerini doğrula.
                for layer in range(depth):
                    assert np.array_equal(z[layer] > 0, reference[layer] > 0)
                    np.testing.assert_allclose(
                        z[layer],
                        reference[layer] * scale ** (layer + 1),
                        atol=1e-12,
                    )
                np.testing.assert_allclose(
                    z[-1], reference[-1] * scale**depth, atol=1e-12
                )
                # V-B: Çıktı hatasını sabitleyerek ölçek etkisini ayır.
                fixed = original_signal.copy()
                for i in range(depth, 0, -1):
                    fixed = (weights[i].T @ fixed) * (z[i - 1] > 0)
                frozen_grad = (fixed @ x.T) / x.shape[1]
                np.testing.assert_allclose(
                    frozen_grad, scale ** (depth - 1) * unscaled,
                    rtol=1e-10, atol=1e-13,
                )
                denom = np.linalg.norm(unscaled)
                scale_checks.append((
                    depth, seed, np.linalg.norm(frozen_grad) / denom,
                    np.linalg.norm(grads[0]) / denom,
                ))
            norms = np.array([np.linalg.norm(g) for g in grads])
            assert np.all(np.isfinite(norms)) and np.all(norms > 0)
            values[name].append(norms)
            for index, norm in enumerate(norms, 1):
                raw.append((depth, seed, name, index, norm))
    for name in cases:
        matrix = np.array(values[name])
        profiles[depth, name] = np.percentile(matrix, [25, 50, 75], axis=0)
        summary.append(
            (
                depth,
                name,
                *profiles[depth, name][:, 0],
                np.median(matrix[:, -1]),
                np.median(matrix[:, 0] / matrix[:, -1]),
            )
        )
    paired = np.array(values["ReLU-He"])[:, 0] / np.array(values["ReLU"])[:, 0]
    paired_rows.append(
        (depth, *np.percentile(paired, [25, 50, 75]), sum(paired > 1))
    )
    print("He / ReLU", depth, np.median(paired), sum(paired > 1))
table("norms", raw)
table("summary", summary)
table("paired", paired_rows)
table("scale_check", scale_checks)

# IV. Çeyrekler arası bant ve medyan, logaritmik düşey eksen.
plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
fig, axes = plt.subplots(2, 2, figsize=(7, 4.25), sharey=True)
for ax, depth in zip(axes.flat, depths):
    layers = np.arange(1, depth + 2)
    for name, color, fmt in zip(
        cases, ["#995024", "#11548a", "#007965"], ["o-", "s--", "^-."]
    ):
        low, mid, high = profiles[depth, name]
        ax.fill_between(layers, low, high, color=color, alpha=0.14)
        ax.semilogy(layers, mid, fmt, color=color, lw=1.25, ms=3.4, label=name)
    ax.set_xticks(layers)
    ax.set_title(f"{depth} gizli katman", fontsize=10)
    ax.set_yticks(10.0 ** np.arange(-9, 0, 2))
    ax.grid(axis="y", alpha=0.3)
fig.legend(
    *axes[0, 0].get_legend_handles_labels(),
    loc="upper center",
    ncol=3,
    frameon=False,
)
fig.supylabel("Ağırlık gradyanının Frobenius normu", fontsize=10)
fig.supxlabel(
    "Ağırlık katmanı (1 = ilk gizli katman, son = çıktı)", fontsize=10
)
fig.tight_layout(rect=(0, 0, 1, 0.94), pad=0.55)
save_plot("profiles")

# V-B, Şekil 3. Aynı tohumda gerçek ve sabit çıktı hatasını karşılaştır.
pairs = np.array([row for row in scale_checks[1:] if row[0] == 12])
fig, ax = plt.subplots(figsize=(4.45, 2.72))
ax.axhline(pairs[0, 2], color="#a44817", lw=1.5, ls="--",
           label="Çıktı hatası sabit (45,25)")
ax.scatter(pairs[:, 1], pairs[:, 3], s=20, c="#125582",
           label="Ağın kendi çıktı hatası", zorder=3)
ax.set(xlim=(-0.6, 19.6), ylim=(12, 51), xticks=range(20),
       xlabel="Rastgelelik tohumu", ylabel="İlk katman norm oranı")
ax.tick_params(axis="x", labelsize=7)
ax.grid(axis="y", alpha=0.25)
ax.legend(loc="lower left", fontsize=8, frameon=False)
fig.tight_layout(pad=0.8)
save_plot("pairs")
