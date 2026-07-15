import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp


# -----------------------------
# Hodgkin-Huxley parameters
# -----------------------------
C_m = 1.0        # uF / cm^2
g_Na = 120.0    # mS / cm^2
g_K = 36.0      # mS / cm^2
g_L = 0.3       # mS / cm^2

E_Na = 50.0     # mV
E_K = -77.0     # mV
E_L = -54.387   # mV


# -----------------------------
# Numerical helper
# -----------------------------
def vtrap(x, y):
    """
    Computes x / (1 - exp(-x/y)) safely near x = 0.
    This avoids division-by-zero errors in HH rate equations.
    """
    if abs(x / y) < 1e-6:
        return y * (1 + x / (2 * y))
    return x / (1 - np.exp(-x / y))


# -----------------------------
# HH voltage-dependent rates
# V is in mV, rates are in ms^-1
# -----------------------------
def alpha_m(V):
    return 0.1 * vtrap(V + 40.0, 10.0)

def beta_m(V):
    return 4.0 * np.exp(-(V + 65.0) / 18.0)

def alpha_h(V):
    return 0.07 * np.exp(-(V + 65.0) / 20.0)

def beta_h(V):
    return 1.0 / (1.0 + np.exp(-(V + 35.0) / 10.0))

def alpha_n(V):
    return 0.01 * vtrap(V + 55.0, 10.0)

def beta_n(V):
    return 0.125 * np.exp(-(V + 65.0) / 80.0)


# -----------------------------
# External input current
# Units: uA / cm^2
# -----------------------------
def I_ext(t):
    if 10.0 <= t <= 40.0:
        return 10.0
    else:
        return 0.0


# -----------------------------
# The HH ODE system
# -----------------------------
def hh_ode_general(t, y, p_m=3.0, p_n=4.0):
    V, m, h, n = y

    I_Na = g_Na * (m ** p_m) * h * (V - E_Na)
    I_K = g_K * (n ** p_n) * (V - E_K)
    I_L = g_L * (V - E_L)

    dVdt = (I_ext(t) - I_Na - I_K - I_L) / C_m
    dmdt = alpha_m(V) * (1 - m) - beta_m(V) * m
    dhdt = alpha_h(V) * (1 - h) - beta_h(V) * h
    dndt = alpha_n(V) * (1 - n) - beta_n(V) * n

    return [dVdt, dmdt, dhdt, dndt]

# -----------------------------
# Initial conditions
# -----------------------------
V0 = -65.0

m0 = alpha_m(V0) / (alpha_m(V0) + beta_m(V0))
h0 = alpha_h(V0) / (alpha_h(V0) + beta_h(V0))
n0 = alpha_n(V0) / (alpha_n(V0) + beta_n(V0))

y0 = [V0, m0, h0, n0]

print("Initial conditions:")
print("V0 =", V0)
print("m0 =", m0)
print("h0 =", h0)
print("n0 =", n0)


# -----------------------------
# Solve the ODE
# -----------------------------
t_start = 0.0
t_end = 60.0
t_eval = np.linspace(t_start, t_end, 6001)

solution = solve_ivp(
    lambda t, y: hh_ode_general(t, y, p_m=3.0, p_n=4.0),
    (t_start, t_end),
    y0,
    t_eval=t_eval,
    max_step=0.01,
    rtol=1e-6,
    atol=1e-9
)

t = solution.t
V = solution.y[0]
m = solution.y[1]
h = solution.y[2]
n = solution.y[3]


# -----------------------------
# Plot voltage
# -----------------------------
plt.figure(figsize=(8, 4))
plt.plot(t, V)
plt.xlabel("Time / ms")
plt.ylabel("Membrane voltage / mV")
plt.title("Hodgkin-Huxley action potential")
plt.grid(True)
plt.show()


# -----------------------------
# Plot gating variables
# -----------------------------
plt.figure(figsize=(8, 4))
plt.plot(t, m, label="m: Na activation")
plt.plot(t, h, label="h: Na inactivation")
plt.plot(t, n, label="n: K activation")
plt.xlabel("Time / ms")
plt.ylabel("Gating variable")
plt.title("HH gating variables")
plt.legend()
plt.grid(True)
plt.show()


# -----------------------------
# Plot input current
# -----------------------------
I_values = np.array([I_ext(time) for time in t])

plt.figure(figsize=(8, 3))
plt.plot(t, I_values)
plt.xlabel("Time / ms")
plt.ylabel("Input current / uA cm^-2")
plt.title("External current input")
plt.grid(True)
plt.show()

def run_hh(p_m=3.0, p_n=4.0, I_amp=10.0, t_end=60.0):
    def I_ext_local(t):
        if 10.0 <= t <= 40.0:
            return I_amp
        return 0.0

    def ode(t, y):
        V, m, h, n = y

        I_Na = g_Na * (m ** p_m) * h * (V - E_Na)
        I_K = g_K * (n ** p_n) * (V - E_K)
        I_L = g_L * (V - E_L)

        dVdt = (I_ext_local(t) - I_Na - I_K - I_L) / C_m
        dmdt = alpha_m(V) * (1 - m) - beta_m(V) * m
        dhdt = alpha_h(V) * (1 - h) - beta_h(V) * h
        dndt = alpha_n(V) * (1 - n) - beta_n(V) * n

        return [dVdt, dmdt, dhdt, dndt]

    t_eval = np.linspace(0.0, t_end, int(t_end * 100) + 1)

    sol = solve_ivp(
        ode,
        (0.0, t_end),
        y0,
        t_eval=t_eval,
        max_step=0.01,
        rtol=1e-6,
        atol=1e-9
    )

    return sol.t, sol.y[0], sol.y[1], sol.y[2], sol.y[3]

plt.figure(figsize=(8, 4))

for p_m_value in [1, 2, 3, 4, 5, 6]:
    t, V, m, h, n = run_hh(p_m=p_m_value, p_n=4.0, I_amp=10.0)
    plt.plot(t, V, label=f"p_m={p_m_value}")

plt.xlabel("Time / ms")
plt.ylabel("Voltage / mV")
plt.title("Effect of sodium activation exponent")
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(8, 4))

for p_n_value in [1, 2, 4, 6, 8]:
    t, V, m, h, n = run_hh(p_m=3.0, p_n=p_n_value, I_amp=10.0)
    plt.plot(t, V, label=f"p_n={p_n_value}")

plt.xlabel("Time / ms")
plt.ylabel("Voltage / mV")
plt.title("Effect of potassium activation exponent")
plt.legend()
plt.grid(True)
plt.show()

def spike_metrics(t, V, threshold=0.0):
    peak_voltage = np.max(V)
    min_voltage = np.min(V)

    above = V > threshold
    spike_count = 0
    spike_times = []

    for i in range(1, len(above)):
        if above[i] and not above[i - 1]:
            spike_count += 1
            spike_times.append(t[i])

    if spike_count > 0:
        first_spike_time = spike_times[0]
    else:
        first_spike_time = None

    return {
        "peak_voltage": peak_voltage,
        "min_voltage": min_voltage,
        "spike_count": spike_count,
        "first_spike_time": first_spike_time
    }

for p_m_value in [1, 2, 3, 4, 5, 6]:
    t, V, m, h, n = run_hh(p_m=p_m_value, p_n=4.0, I_amp=10.0)
    metrics = spike_metrics(t, V)

    print("p_m =", p_m_value)
    print(metrics)
    print()