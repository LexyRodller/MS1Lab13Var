import numpy as np
import math
from scipy.stats import norm
import matplotlib.pyplot as plt

# Листинг 1 - Генератор случайной величины Эрланга
def erlang_random(b, c, size=1):
    c_int = int(max(1, round(c)))
    return -b * np.log(np.prod(np.random.random((c_int, size)), axis=0))

# Листинг 4 – Формирование плана факторов
nf = 2
minf = np.array([-1.0, 3.0])
maxf = np.array([3.0, 4.0])

# Генерация дробного двухуровневого плана
a = np.array([-1, +1, -1, +1])
b = np.array([-1, -1, +1, +1])
ab = a * b
fracplan = np.column_stack((a, b, ab))
N = 2 ** nf

print("fracplan =")
print(fracplan)

# Фактивный фактор
fitffact = np.ones((N, 1))
X = np.column_stack((fitffact, fracplan)).T
print("\nX =")
print(X)

# Преобразование уровней плана в реальные значения факторов
fraceks = np.zeros((N, nf))
for i in range(nf):
    for j in range(N):
        fraceks[j, i] = minf[i] + (fracplan[j, i] + 1) * (maxf[i] - minf[i]) / 2

print("fraceks =\n", fraceks)

# Листинг 6 – Определение требуемого числа испытаний для вероятности
d = 0.6
alpha = 0.7
tkr_alpha = norm.ppf(1 - alpha / 2)
NE = int(np.ceil(tkr_alpha ** 2 / (4 * d ** 2)))
print(f"Требуемое число испытаний NE = {NE}")

# Листинг 8 – Проведение экспериментов для P(Z > 3)
Y = np.zeros(N)

for j in range(N):
    b_val = fraceks[j, 0]
    c_val = int(round(fraceks[j, 1]))  # c должно быть целым

    # Защита: если b_val <= 0 - ставим небольшой положительный параметр.
    if b_val <= 0:
        b_val = 0.1

    u = erlang_random(b_val, c_val, NE)
    DX = np.mean(u > 3)   # доля испытаний, где X > 3
    Y[j] = DX

print("Y =", Y)

# Листинг 10 – Построение экспериментальной регрессии
X_design = np.column_stack((np.ones(N), fracplan))
C = X_design.T @ X_design
r_ = np.linalg.solve(C, X_design.T @ Y)
print("Коэффициенты регрессии r_ =", r_)

# Подготовка единой сетки для визуализации
b_min_plot = max(0.1, minf[0])
b_max_plot = maxf[0]
b_vals = np.linspace(b_min_plot, b_max_plot, 41)   # 41 точка по b (горизонтально)
c_vals = np.arange(int(minf[1]), int(maxf[1]) + 1, 1)  # целые значения c

B_grid, C_grid = np.meshgrid(b_vals, c_vals)

# Нормированные переменные для регрессии должны строиться по тем же b_vals, c_vals
An = 2 * (b_vals - minf[0]) / (maxf[0] - minf[0]) - 1
Bn = 2 * (c_vals - minf[1]) / (maxf[1] - minf[1]) - 1
An_grid, Bn_grid = np.meshgrid(An, Bn)

# Экспериментальная поверхность по регрессии Yc
Yc = r_[0] + An_grid * r_[1] + Bn_grid * r_[2] + An_grid * Bn_grid * r_[3]

# Эрланг-плотность и численный интеграл
def erlang_pdf(x, b, c):
    if x < 0 or b <= 0 or c < 1:
        return 0.0
    c_int = int(max(1, round(c)))
    denom = (b ** c_int) * math.factorial(c_int - 1)
    return (x ** (c_int - 1)) * math.exp(-x / b) / denom

def erlang_tail_prob(b, c):
    if b <= 0:
        return 0.0
    x_max = max(3 + 10 * b, 10 * b, 50.0)
    x = np.linspace(3.0, x_max, 10000)
    # векторизуем вызов PDF
    y = np.array([erlang_pdf(xi, b, c) for xi in x])
    integral = np.trapezoid(y, x)
    return integral

# Векторизуем по сетке
erlang_tail_vec = np.vectorize(erlang_tail_prob)
Yo = erlang_tail_vec(B_grid, C_grid)

# Построение графиков
fig = plt.figure(figsize=(14, 6))

# Экспериментальная поверхность
ax1 = fig.add_subplot(121, projection='3d')
ax1.plot_surface(B_grid, C_grid, Yc, cmap='viridis', alpha=0.8)
ax1.set_xlabel('b (scale)')
ax1.set_ylabel('c (shape, integer)')
ax1.set_zlabel('P(X > 3)')
ax1.set_title('Экспериментальная поверхность')

# Теоретическая поверхность
ax2 = fig.add_subplot(122, projection='3d')
ax2.plot_surface(B_grid, C_grid, Yo, cmap='plasma', alpha=0.8)
ax2.set_xlabel('b (scale)')
ax2.set_ylabel('c (shape, integer)')
ax2.set_zlabel('P(X > 3)')
ax2.set_title('Теоретическая поверхность')

plt.tight_layout()
plt.savefig('experimental_and_theoretical.png', dpi=300, bbox_inches='tight')
plt.show()
