"""Ek denetimleri. Çalıştırma: python verify.py"""

import math
import runpy
from pathlib import Path

import numpy as np

# Ana deneyleri üret, sonra (4) ile (11)–(12) için ek kontrolleri uygula.
data = runpy.run_path(str(Path(__file__).with_name("run.py")))
x, _, weights, biases = data["example_network"]()
a, _ = data["forward"](x, weights, biases)
jac = np.eye(2)
for i in range(2):
    slope = (a[i + 1] * (1 - a[i + 1])).ravel()
    jac = np.diag(slope) @ weights[i] @ jac


def scalar_forward(t):
    """Denklem (13) için matris kodundan bağımsız ileri geçiş."""
    h1 = 1 / (1 + math.exp(-(0.2 * t[0] - 0.3 * t[1] + 0.1)))
    h2 = 1 / (1 + math.exp(-(0.4 * t[0] + 0.1 * t[1] - 0.2)))
    return 1 / (1 + math.exp(-(0.5 * h1 - 0.4 * h2 + 0.1)))


# Bileşik Jakobiyenin iki elemanını girdi yönlerinde denetle.
x = x.ravel()
numeric = np.array([
    (scalar_forward(x + u) - scalar_forward(x - u)) / 2e-5
    for u in np.eye(2) * 1e-5
])
np.testing.assert_allclose(jac[0], numeric, atol=1e-10, rtol=0)
print("Jakobiyen en büyük mutlak fark", max(abs(jac[0] - numeric)))

# Tablo II için adım duyarlılığı. Her koşul dokuz parametreyi sınar.
for kind in ["sigmoid", "tanh", "relu", "gelu"]:
    for step in [1e-4, 1e-5, 1e-6]:
        _, relative = data["gradient_check"](
            data["X_xor"], data["Y_xor"], data["W_check"],
            data["b_check"], kind, step,
        )
        print(kind, step, relative)
        assert relative < 1e-7
