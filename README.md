import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import dlti, dimpulse
from sklearn.metrics import mean_squared_error

# 1. Tạo tín hiệu sin
f = 5  # Hz
T = 0.01  # s
n = np.arange(0, 200)
x = np.sin(2 * np.pi * f * n * T)

# 2. Giả lập mất mẫu
x_missing = x.copy()
missing_indices = np.random.choice(n, size=int(0.2 * len(n)), replace=False)
x_missing[missing_indices] = np.nan

# 3. Nội suy tuyến tính
x_interp = x_missing.copy()
for i in missing_indices:
    if i > 0 and i < len(x) - 1 and not np.isnan(x_missing[i - 1]) and not np.isnan(x_missing[i + 1]):
        x_interp[i] = 0.5 * (x_missing[i - 1] + x_missing[i + 1])
    else:
        x_interp[i] = 0  # fallback nếu không nội suy được

# 4. Tính sai số MSE
mse = mean_squared_error(x, x_interp)
print(f"MSE giữa tín hiệu gốc và khôi phục: {mse:.5f}")

# 5. Vẽ biểu đồ tín hiệu
plt.figure(figsize=(10, 5))
plt.plot(n, x, label='Tín hiệu gốc', color='blue')
plt.plot(n, x_interp, label='Tín hiệu khôi phục', color='orange', linestyle='--')
plt.scatter(missing_indices, x_missing[missing_indices], color='red', label='Mẫu bị mất')
plt.legend()
plt.title('Khôi phục tín hiệu mất mẫu bằng nội suy tuyến tính')
plt.xlabel('n')
plt.ylabel('x(n)')
plt.grid(True)
plt.tight_layout()
plt.show()

# 6. Mô hình hóa hệ thống nội suy tuyến tính: H(z) = 0.5(z + z^-1)
num = [0.5, 0, 0.5]  # tương ứng với z^-1, z^0, z^1
den = [1]            # hệ thống FIR
system = dlti(num, den)
t, h = dimpulse(system, n=10)

# 7. Vẽ đáp ứng xung
plt.stem(t, np.squeeze(h), use_line_collection=True)
plt.title('Đáp ứng xung của hệ thống nội suy tuyến tính')
plt.xlabel('n')
plt.ylabel('h(n)')
plt.grid(True)
plt.tight_layout()
plt.show()

