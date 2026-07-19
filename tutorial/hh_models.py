"""Stable Hodgkin-Huxley simulators used by the PEBBLE tutorial.

The notebook owns the teaching narrative and visualisations.  This module owns
the numerical implementation so that rearranging teaching cells does not
silently change the models being compared.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp


HH = {
    "C_m": 1.0,       # uF / cm^2
    "g_Na": 120.0,    # mS / cm^2
    "g_K": 36.0,
    "g_L": 0.3,
    "E_Na": 50.0,     # mV
    "E_K": -77.0,
    "E_L": -54.387,
}


def _vtrap(x, y):
    """Numerically stable evaluation of x / (exp(x/y) - 1)."""
    z = np.asarray(x, dtype=float) / y
    return np.where(
        np.abs(z) < 1e-7,
        y * (1.0 - z / 2.0),
        np.asarray(x, dtype=float) / np.expm1(z),
    )


def alpha_m(V):
    return 0.1 * _vtrap(-(V + 40.0), 10.0)


def beta_m(V):
    return 4.0 * np.exp(-(V + 65.0) / 18.0)


def alpha_h(V):
    return 0.07 * np.exp(-(V + 65.0) / 20.0)


def beta_h(V):
    return 1.0 / (1.0 + np.exp(-(V + 35.0) / 10.0))


def alpha_n(V):
    return 0.01 * _vtrap(-(V + 55.0), 10.0)


def beta_n(V):
    return 0.125 * np.exp(-(V + 65.0) / 80.0)


def gate_inf(alpha, beta, V):
    a = alpha(V)
    b = beta(V)
    return a / (a + b)


def gate_tau(alpha, beta, V):
    return 1.0 / (alpha(V) + beta(V))


def m_inf(V):
    return gate_inf(alpha_m, beta_m, V)


def h_inf(V):
    return gate_inf(alpha_h, beta_h, V)


def n_inf(V):
    return gate_inf(alpha_n, beta_n, V)


def tau_m(V):
    return gate_tau(alpha_m, beta_m, V)


def tau_h(V):
    return gate_tau(alpha_h, beta_h, V)


def tau_n(V):
    return gate_tau(alpha_n, beta_n, V)


def step_current(t, amplitude=10.0, start=5.0, end=6.0):
    """Return a square current pulse in uA/cm^2."""
    return amplitude if start <= t <= end else 0.0


def resting_state(V_rest=-65.0):
    """Return the full HH state at steady gating for ``V_rest``."""
    return np.array(
        [
            V_rest,
            float(m_inf(V_rest)),
            float(h_inf(V_rest)),
            float(n_inf(V_rest)),
        ]
    )


def hh_rhs(t, y, amplitude, start, end):
    V, m, h, n = y
    I_ext = step_current(t, amplitude, start, end)

    I_Na = HH["g_Na"] * m**3 * h * (V - HH["E_Na"])
    I_K = HH["g_K"] * n**4 * (V - HH["E_K"])
    I_L = HH["g_L"] * (V - HH["E_L"])

    dV = (I_ext - I_Na - I_K - I_L) / HH["C_m"]
    dm = alpha_m(V) * (1.0 - m) - beta_m(V) * m
    dh = alpha_h(V) * (1.0 - h) - beta_h(V) * h
    dn = alpha_n(V) * (1.0 - n) - beta_n(V) * n

    return [dV, dm, dh, dn]


def simulate_hh(amplitude=10.0, start=5.0, end=6.0, t_end=45.0):
    """Simulate the four-state Hodgkin-Huxley model."""
    t = np.linspace(0.0, t_end, int(t_end * 100) + 1)
    solution = solve_ivp(
        hh_rhs,
        (0.0, t_end),
        resting_state(),
        t_eval=t,
        args=(amplitude, start, end),
        max_step=0.02,
        rtol=1e-7,
        atol=1e-9,
    )
    if not solution.success:
        raise RuntimeError(solution.message)

    V, m, h, n = solution.y
    I_ext = np.array(
        [step_current(x, amplitude, start, end) for x in solution.t]
    )
    I_Na = HH["g_Na"] * m**3 * h * (V - HH["E_Na"])
    I_K = HH["g_K"] * n**4 * (V - HH["E_K"])
    I_L = HH["g_L"] * (V - HH["E_L"])

    return {
        "t": solution.t,
        "V": V,
        "m": m,
        "h": h,
        "n": n,
        "I_ext": I_ext,
        "I_Na": I_Na,
        "I_K": I_K,
        "I_L": I_L,
    }


def hh_three_variable_rhs(t, y, amplitude, start, end):
    """HH dynamics after replacing the fast gate m by m_inf(V)."""
    V, h, n = y
    I_ext = step_current(t, amplitude, start, end)
    m = float(m_inf(V))

    I_Na = HH["g_Na"] * m**3 * h * (V - HH["E_Na"])
    I_K = HH["g_K"] * n**4 * (V - HH["E_K"])
    I_L = HH["g_L"] * (V - HH["E_L"])

    dV = (I_ext - I_Na - I_K - I_L) / HH["C_m"]
    dh = (float(h_inf(V)) - h) / float(tau_h(V))
    dn = (float(n_inf(V)) - n) / float(tau_n(V))
    return [dV, dh, dn]


def simulate_hh_three_variable(
    amplitude=10.0,
    start=5.0,
    end=6.0,
    t_end=45.0,
):
    """Simulate the three-state fast-m reduction."""
    t = np.linspace(0.0, t_end, int(t_end * 100) + 1)
    y0_full = resting_state()
    y0 = [y0_full[0], y0_full[2], y0_full[3]]

    solution = solve_ivp(
        hh_three_variable_rhs,
        (0.0, t_end),
        y0,
        t_eval=t,
        args=(amplitude, start, end),
        max_step=0.02,
        rtol=1e-7,
        atol=1e-9,
    )
    if not solution.success:
        raise RuntimeError(solution.message)

    return {
        "t": solution.t,
        "V": solution.y[0],
        "h": solution.y[1],
        "n": solution.y[2],
    }


def fit_h_from_n(n, h):
    """Fit the trajectory-specific approximation h = a - b*n."""
    n = np.asarray(n, dtype=float)
    h = np.asarray(h, dtype=float)

    linear_slope, linear_intercept = np.polyfit(n, h, 1)
    a_fit = float(linear_intercept)
    b_fit = float(-linear_slope)
    h_pred = a_fit - b_fit * n

    ss_res = np.sum((h - h_pred) ** 2)
    ss_tot = np.sum((h - np.mean(h)) ** 2)
    r_squared = float(1.0 - ss_res / ss_tot)
    return a_fit, b_fit, r_squared


def h_from_n(n, a_fit, b_fit):
    """Map n onto the fitted effective sodium-inactivation coordinate."""
    return np.clip(a_fit - b_fit * n, 0.0, 1.0)


def hh_two_variable_rhs(t, y, amplitude, start, end, a_fit, b_fit):
    """HH dynamics after retaining V and one effective recovery coordinate."""
    V, n = y
    I_ext = step_current(t, amplitude, start, end)

    m = float(m_inf(V))
    h = float(h_from_n(n, a_fit, b_fit))

    I_Na = HH["g_Na"] * m**3 * h * (V - HH["E_Na"])
    I_K = HH["g_K"] * n**4 * (V - HH["E_K"])
    I_L = HH["g_L"] * (V - HH["E_L"])

    dV = (I_ext - I_Na - I_K - I_L) / HH["C_m"]
    dn = (float(n_inf(V)) - n) / float(tau_n(V))
    return [dV, dn]


def simulate_hh_two_variable(
    amplitude=10.0,
    start=5.0,
    end=6.0,
    t_end=45.0,
    *,
    a_fit,
    b_fit,
):
    """Simulate the two-state V-n model with an explicit fitted h(n)."""
    t = np.linspace(0.0, t_end, int(t_end * 100) + 1)
    y0_full = resting_state()
    y0 = [y0_full[0], y0_full[3]]

    solution = solve_ivp(
        hh_two_variable_rhs,
        (0.0, t_end),
        y0,
        t_eval=t,
        args=(amplitude, start, end, a_fit, b_fit),
        max_step=0.02,
        rtol=1e-7,
        atol=1e-9,
    )
    if not solution.success:
        raise RuntimeError(solution.message)

    return {"t": solution.t, "V": solution.y[0], "n": solution.y[1]}


def detect_spikes(t, V, threshold=0.0):
    """Return linearly interpolated upward threshold-crossing times."""
    t = np.asarray(t, dtype=float)
    V = np.asarray(V, dtype=float)
    indices = np.where((V[:-1] < threshold) & (V[1:] >= threshold))[0]
    spike_times = []
    for i in indices:
        fraction = (threshold - V[i]) / (V[i + 1] - V[i])
        spike_times.append(t[i] + fraction * (t[i + 1] - t[i]))
    return np.asarray(spike_times)


__all__ = [
    "HH",
    "alpha_h",
    "alpha_m",
    "alpha_n",
    "beta_h",
    "beta_m",
    "beta_n",
    "detect_spikes",
    "fit_h_from_n",
    "h_from_n",
    "h_inf",
    "m_inf",
    "n_inf",
    "resting_state",
    "simulate_hh",
    "simulate_hh_three_variable",
    "simulate_hh_two_variable",
    "step_current",
    "tau_h",
    "tau_m",
    "tau_n",
]
