import numpy as np
import pandas as pd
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


def run_hh_with_currents(p_m=3.0, p_n=4.0, I_amp=10.0, t_end=60.0):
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

    t = sol.t
    V, m, h, n = sol.y

    I_Na = g_Na * (m ** p_m) * h * (V - E_Na)
    I_K = g_K * (n ** p_n) * (V - E_K)
    I_L = g_L * (V - E_L)

    return t, V, m, h, n, I_Na, I_K, I_L

def design_score(p_m, p_n, I_amp=10.0):
    t, V, m, h, n, I_Na, I_K, I_L = run_hh_with_currents(
        p_m=p_m,
        p_n=p_n,
        I_amp=I_amp
    )

    threshold = 0.0
    above = V > threshold

    spike_times = []
    for i in range(1, len(above)):
        if above[i] and not above[i - 1]:
            spike_times.append(t[i])

    spike_count = len(spike_times)

    if spike_count == 0:
        failure_penalty = 1000.0
        latency = 100.0
    else:
        failure_penalty = 0.0
        latency = spike_times[0] - 10.0

    # Crude energy proxy.
    # Units: roughly current density × time.
    energy_cost = np.trapezoid(np.abs(I_Na) + np.abs(I_K), t)

    # Recovery: how far from rest at the end?
    V_rest = -65.0
    recovery_cost = abs(V[-1] - V_rest)

    # Penalise excessive depolarisation or hyperpolarisation.
    voltage_penalty = 0.0
    if np.max(V) > 60.0:
        voltage_penalty += 100.0 * (np.max(V) - 60.0)
    if np.min(V) < -90.0:
        voltage_penalty += 100.0 * (-90.0 - np.min(V))

    # Weights: arbitrary first attempt.
    J = (
        1.0 * latency
        + 0.001 * energy_cost
        + 1.0 * recovery_cost
        + failure_penalty
        + voltage_penalty
    )

    return {
        "p_m": p_m,
        "p_n": p_n,
        "score": J,
        "spike_count": spike_count,
        "latency": latency,
        "energy_cost": energy_cost,
        "recovery_cost": recovery_cost,
        "peak_voltage": np.max(V),
        "min_voltage": np.min(V)
    }

results = []

for p_m in [1, 2, 3, 4, 5, 6]:
    for p_n in [1, 2, 3, 4, 5, 6, 7, 8]:
        result = design_score(p_m, p_n, I_amp=10.0)
        results.append(result)

# Sort by score: lower is better
results_sorted = sorted(results, key=lambda x: x["score"])

for r in results_sorted[:10]:
    print(r)


def make_noisy_current(I_base=10.0, noise_std=0.0, seed=0, dt_noise=0.05):
    """
    Returns a function I_ext(t) with piecewise-constant Gaussian noise.
    I_base is applied only between 10 and 40 ms.
    """
    rng = np.random.default_rng(seed)
    noise_times = np.arange(0.0, 60.0 + dt_noise, dt_noise)
    noise_values = rng.normal(0.0, noise_std, size=len(noise_times))

    def I_ext_local(t):
        if 10.0 <= t <= 40.0:
            idx = int(t / dt_noise)
            idx = min(idx, len(noise_values) - 1)
            return I_base + noise_values[idx]
        return 0.0

    return I_ext_local

def run_hh_design(
    p_m=3.0,
    p_n=4.0,
    I_base=10.0,
    noise_std=0.0,
    seed=0,
    t_end=60.0
):
    I_ext_local = make_noisy_current(
        I_base=I_base,
        noise_std=noise_std,
        seed=seed
    )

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

    t = sol.t
    V, m, h, n = sol.y

    I_Na = g_Na * (m ** p_m) * h * (V - E_Na)
    I_K = g_K * (n ** p_n) * (V - E_K)
    I_L = g_L * (V - E_L)

    return t, V, m, h, n, I_Na, I_K, I_L

def detect_upward_crossings(t, V, threshold=0.0):
    above = V > threshold
    spike_times = []

    for i in range(1, len(above)):
        if above[i] and not above[i - 1]:
            spike_times.append(t[i])

    return np.array(spike_times)


def extract_metrics(t, V, I_Na, I_K, threshold=0.0, stim_on=10.0, stim_off=40.0):
    spike_times = detect_upward_crossings(t, V, threshold=threshold)

    spontaneous_spikes = spike_times[spike_times < stim_on]
    evoked_spikes = spike_times[spike_times >= stim_on]

    if len(evoked_spikes) > 0:
        first_evoked_spike_time = evoked_spikes[0]
        latency = first_evoked_spike_time - stim_on
    else:
        first_evoked_spike_time = np.nan
        latency = np.nan

    energy_cost = np.trapezoid(np.abs(I_Na) + np.abs(I_K), t)

    V_rest = -65.0
    recovery_error = abs(V[-1] - V_rest)

    return {
        "total_spike_count": len(spike_times),
        "spike_count": len(evoked_spikes),
        "spontaneous_spike_count": len(spontaneous_spikes),
        "first_evoked_spike_time": first_evoked_spike_time,
        "latency": latency,
        "peak_voltage": np.max(V),
        "min_voltage": np.min(V),
        "energy_cost": energy_cost,
        "recovery_error": recovery_error
    }

results = []

p_m_values = np.array([1, 2, 3, 4, 5, 6])
p_n_values = np.array([1, 2, 3, 4, 5, 6, 7, 8])

for p_m in p_m_values:
    for p_n in p_n_values:
        t, V, m, h, n, I_Na, I_K, I_L = run_hh_design(
            p_m=p_m,
            p_n=p_n,
            I_base=10.0,
            noise_std=0.0,
            seed=0
        )

        metrics = extract_metrics(t, V, I_Na, I_K)

        metrics["p_m"] = p_m
        metrics["p_n"] = p_n

        results.append(metrics)

df = pd.DataFrame(results)
print(df.head())

pivot_latency = df.pivot(index="p_n", columns="p_m", values="latency")

plt.figure(figsize=(7, 5))
plt.imshow(
    pivot_latency,
    origin="lower",
    aspect="auto",
    extent=[
        p_m_values.min(),
        p_m_values.max(),
        p_n_values.min(),
        p_n_values.max()
    ]
)
plt.colorbar(label="Latency / ms")
plt.xlabel("Sodium exponent p_m")
plt.ylabel("Potassium exponent p_n")
plt.title("Latency landscape")
plt.show()

pivot_energy = df.pivot(index="p_n", columns="p_m", values="energy_cost")

plt.figure(figsize=(7, 5))
plt.imshow(
    pivot_energy,
    origin="lower",
    aspect="auto",
    extent=[
        p_m_values.min(),
        p_m_values.max(),
        p_n_values.min(),
        p_n_values.max()
    ]
)
plt.colorbar(label="Energy proxy")
plt.xlabel("Sodium exponent p_m")
plt.ylabel("Potassium exponent p_n")
plt.title("Energy landscape")
plt.show()

pivot_recovery = df.pivot(index="p_n", columns="p_m", values="recovery_error")

plt.figure(figsize=(7, 5))
plt.imshow(
    pivot_recovery,
    origin="lower",
    aspect="auto",
    extent=[
        p_m_values.min(),
        p_m_values.max(),
        p_n_values.min(),
        p_n_values.max()
    ]
)
plt.colorbar(label="Recovery error / mV")
plt.xlabel("Sodium exponent p_m")
plt.ylabel("Potassium exponent p_n")
plt.title("Recovery landscape")
plt.show()

plt.figure(figsize=(6, 5))

plt.scatter(
    df["latency"],
    df["energy_cost"],
    c=df["p_m"],
)

plt.colorbar(label="p_m")
plt.xlabel("Latency / ms")
plt.ylabel("Energy proxy")
plt.title("Energy-latency trade-off")
plt.show()

hh_row = df.iloc[
    ((df["p_m"] - 3.0).abs() + (df["p_n"] - 4.0).abs()).argmin()
]

plt.figure(figsize=(6, 5))
plt.scatter(df["latency"], df["energy_cost"], c=df["p_m"])
plt.scatter(
    hh_row["latency"],
    hh_row["energy_cost"],
    marker="x",
    s=100,
    label="Classical HH approx."
)
plt.colorbar(label="p_m")
plt.xlabel("Latency / ms")
plt.ylabel("Energy proxy")
plt.title("Energy-latency trade-off")
plt.legend()
plt.show()

def noise_false_positive_rate(
    p_m,
    p_n,
    I_base=2.0,
    noise_std=2.0,
    n_trials=3
):
    false_spikes = 0

    for seed in range(n_trials):
        t, V, m, h, n, I_Na, I_K, I_L = run_hh_design(
            p_m=p_m,
            p_n=p_n,
            I_base=I_base,
            noise_std=noise_std,
            seed=seed
        )

        metrics = extract_metrics(t, V, I_Na, I_K)

        if metrics["spike_count"] > 0:
            false_spikes += 1

    return false_spikes / n_trials

false_positive_rates = []

for _, row in df.iterrows():
    rate = noise_false_positive_rate(
        p_m=row["p_m"],
        p_n=row["p_n"],
        I_base=2.0,
        noise_std=2.0,
        n_trials=20
    )
    false_positive_rates.append(rate)

df["false_positive_rate"] = false_positive_rates

def is_pareto_efficient(costs):
    """
    costs: array of shape (n_points, n_objectives)
    Lower cost is better for every objective.

    Returns:
    Boolean array where True means the point is Pareto efficient.
    """
    n_points = costs.shape[0]
    is_efficient = np.ones(n_points, dtype=bool)

    for i in range(n_points):
        if not is_efficient[i]:
            continue

        # A point j dominates point i if:
        # costs[j] <= costs[i] for all objectives
        # and costs[j] < costs[i] for at least one objective.
        dominated_by_someone = np.any(
            np.all(costs <= costs[i], axis=1)
            &
            np.any(costs < costs[i], axis=1)
        )

        if dominated_by_someone:
            is_efficient[i] = False

    return is_efficient

# Add false-positive rate only to valid evoked-spiking, non-spontaneous designs
df_valid = df[
    (df["spike_count"] >= 1) &
    (df["spontaneous_spike_count"] == 0)
].copy()

df["false_positive_rate"] = np.nan

for count, idx in enumerate(df_valid.index):
    row = df.loc[idx]

    if count % 10 == 0:
        print(f"Computing noise robustness {count}/{len(df_valid)}")

    rate = noise_false_positive_rate(
        p_m=row["p_m"],
        p_n=row["p_n"],
        I_base=2.0,
        noise_std=2.0,
        n_trials=3
    )

    df.loc[idx, "false_positive_rate"] = rate

# Refresh df_valid after adding false-positive rates
df_valid = df[
    (df["spike_count"] >= 1) &
    (df["spontaneous_spike_count"] == 0)
].copy()

cost_columns = [
    "latency",
    "energy_cost",
    "recovery_error",
    "false_positive_rate"
]

df_valid = df_valid.dropna(subset=cost_columns).copy()

costs = df_valid[cost_columns].to_numpy()

pareto_mask = is_pareto_efficient(costs)

df_valid["pareto_efficient"] = pareto_mask

pareto_df = df_valid[df_valid["pareto_efficient"]].copy()

pareto_table = pareto_df[
    ["p_m", "p_n", "latency", "energy_cost", "recovery_error", "false_positive_rate"]
].sort_values(["latency", "energy_cost"])

print("\nPareto-efficient designs:")
print(pareto_table.to_string(index=False))

df.to_csv("hh_exponent_design_space.csv", index=False)
pareto_table.to_csv("hh_pareto_designs.csv", index=False)

print("\nRegime counts:")
print("Total designs:", len(df))
print("Spontaneous designs:", (df["spontaneous_spike_count"] > 0).sum())
print("Evoked-spiking designs:", (df["spike_count"] > 0).sum())
print("Silent designs:", ((df["total_spike_count"] == 0)).sum())

clean_evoked = df[
    (df["spontaneous_spike_count"] == 0) &
    (df["spike_count"] >= 1)
].copy()

print("\nClean evoked-spiking designs:")
print(
    clean_evoked[
        ["p_m", "p_n", "spike_count", "latency", "energy_cost", "recovery_error", "peak_voltage", "min_voltage"]
    ]
    .sort_values(["spike_count", "latency", "energy_cost"])
    .to_string(index=False)
)

spontaneous = df[df["spontaneous_spike_count"] > 0].copy()

print("\nSpontaneous designs:")
print(
    spontaneous[
        ["p_m", "p_n", "total_spike_count", "spontaneous_spike_count", "peak_voltage", "energy_cost", "recovery_error"]
    ]
    .sort_values(["p_m", "p_n"])
    .to_string(index=False)
)

def classify_regime(row):
    spontaneous = row["spontaneous_spike_count"]
    evoked = row["spike_count"]

    if spontaneous > 0:
        return "spontaneous"

    if evoked == 0:
        return "silent"

    if evoked == 1:
        return "single evoked spike"

    if evoked > 1:
        return "multiple evoked spikes"

    return "unclassified"


df["regime"] = df.apply(classify_regime, axis=1)

print("\nRegime table:")
print(
    df[["p_m", "p_n", "regime", "spike_count", "spontaneous_spike_count", "latency", "energy_cost", "recovery_error"]]
    .sort_values(["p_m", "p_n"])
    .to_string(index=False)
)

print("\nRegime counts:")
print(df["regime"].value_counts())

regime_to_code = {
    "silent": 0,
    "single evoked spike": 1,
    "multiple evoked spikes": 2,
    "spontaneous": 3
}

df["regime_code"] = df["regime"].map(regime_to_code)

pivot_regime = df.pivot(index="p_n", columns="p_m", values="regime_code")

plt.figure(figsize=(7, 5))
plt.imshow(
    pivot_regime,
    origin="lower",
    aspect="auto",
    extent=[
        df["p_m"].min(),
        df["p_m"].max(),
        df["p_n"].min(),
        df["p_n"].max()
    ]
)

plt.colorbar(
    ticks=[0, 1, 2, 3],
    label="Regime code"
)

plt.xlabel("Sodium exponent p_m")
plt.ylabel("Potassium exponent p_n")
plt.title("Dynamical regimes in HH exponent design space")
plt.show()