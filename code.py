import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# -------------------------------
# Parameters (common to all scenarios, except institutional quality nu)
# -------------------------------

# Economic parameters
s = 0.25          # domestic savings rate
delta_K = 0.06    # capital depreciation
sigma = 0.35      # FDI spillover efficiency
phi = 3.0         # rent-seeking friction on FDI

# Technology parameters
alpha = 0.20      # learning-by-doing coefficient
beta = 0.10       # FDI tech transfer efficiency
theta = 2.0       # rent-seeking blockage of tech absorption
lambda_A = 0.03   # technology obsolescence

# Rent-seeking parameters
mu = 0.10         # rent-seeking generation from soft policy
xi_R = 0.03       # scale effect of output on rent-seeking
eta_R = 0.02      # sensitivity of rent-seeking to output

# Domestic value retention (D)
psi = 2.0         # FDI extractive propensity
xi_D = 3.0        # tech absorption efficiency for D

# Export competitiveness (E)
omega = 2.0       # scale threshold
eta_E = 0.03      # sensitivity to capital scale

# FDI dynamics
kappa = 0.20      # adjustment speed
F_max = 150.0     # maximum FDI stock (US$ billion)
rho = 8.0         # steepness of FDI response to u
u_crit = 0.75     # threshold policy stringency
zeta = 2.0        # rent-seeking penalty on FDI
delta_F = 0.03    # FDI depreciation/divestment

# Production function (Cobb-Douglas)
alpha_Y = 0.35    # capital elasticity
L_max = 5.0       # maximum skilled labor pool (million)
zeta_L = 0.08     # training effectiveness
delta_L = 0.02    # skill obsolescence

# Policy feedback parameters
u0_start = None   # will be set per scenario
kappa_u = 0.5     # how fast policy responds to technology gap
eta_u = 0.3       # how much rent-seeking increases stringency
A_target = 0.8    # target technology level for liberalization

# Simulation time
T_years = 40.0
dt_eval = 0.1

# -------------------------------
# System of ODEs
# -------------------------------
def industrial_odes(t, y, params):
    """
    y = [K, A, R, L, F]
    returns derivatives
    """
    K, A, R, L, F = y
    # Enforce physical bounds
    K = max(K, 0.0)
    A = max(A, 0.0)
    R = np.clip(R, 0.0, 1.0)
    L = max(L, 0.0)
    # Unpack parameters
    u = params['u_func'](t, A, R)  # policy stringency (control)
    
    # Manufacturing output (Cobb-Douglas)
    # First compute D and E (algebraic)
    D = 1.0 / (1.0 + params['psi'] * (1 - u) * np.exp(-params['xi_D'] * A))
    E = (A * (1 - R)) / (1.0 + params['omega'] * np.exp(-params['eta_E'] * K))
    Y = (K ** params['alpha_Y']) * ((A * L) ** (1 - params['alpha_Y'])) * D * E
    
    # 1. Capital accumulation (rent-seeking can block FDI spillover but not reverse it)
    dK_dt = params['s'] * Y - params['delta_K'] * K + params['sigma'] * F * max(0.0, 1 - params['phi'] * R) * u
    
    # 2. Technology dynamics (rent-seeking can block tech transfer but not reverse it)
    dA_dt = (params['alpha'] * (Y / (K + 1e-8)) * u * (1 - R) +
             params['beta'] * F * u * max(0.0, 1 - params['theta'] * R) -
             params['lambda_A'] * A)
    dA_dt = np.clip(dA_dt, -0.5, 0.5)  # stability
    
    # 3. Rent-seeking dynamics (source term scaled by (1-R) so R=1 is a natural ceiling)
    dR_dt = (params['mu'] * (1 - u) * (1 - R) -
             params['nu'] * R +
             params['xi_R'] * (R / (1 + R)) * (1 - np.exp(-params['eta_R'] * Y)))
    dR_dt = np.clip(dR_dt, -0.2, 0.2)
    
    # 4. Skilled labor dynamics
    dL_dt = params['zeta_L'] * u * (1 - R) * (params['L_max'] - L) - params['delta_L'] * L
    dL_dt = np.clip(dL_dt, -0.5, 0.5)
    
    # 5. FDI dynamics (mean-reverting with policy-dependent target)
    F_target = params['F_max'] / (1.0 + np.exp(-params['rho'] * (u - params['u_crit']))) * np.exp(-params['zeta'] * R)
    dF_dt = params['kappa'] * (F_target - F) - params['delta_F'] * F
    dF_dt = np.clip(dF_dt, -10, 10)
    
    return [dK_dt, dA_dt, dR_dt, dL_dt, dF_dt]

# -------------------------------
# Policy function (feedback)
# -------------------------------
def make_policy_func(u0, kappa_u, eta_u, A_target):
    def policy(t, A, R):
        # Gradual liberalization as technology improves, but tighten if rent-seeking rises
        u = u0 + kappa_u * (A_target - A) - eta_u * R
        return np.clip(u, 0.0, 1.0)
    return policy

# -------------------------------
# Simulation runner
# -------------------------------
def run_scenario(name, params_override, u0, initial_conditions):
    # Create parameter dict with defaults
    default_params = {
        's': s, 'delta_K': delta_K, 'sigma': sigma, 'phi': phi,
        'alpha': alpha, 'beta': beta, 'theta': theta, 'lambda_A': lambda_A,
        'mu': mu, 'xi_R': xi_R, 'eta_R': eta_R, 'nu': 0.08,  # default, will override
        'psi': psi, 'xi_D': xi_D, 'omega': omega, 'eta_E': eta_E,
        'kappa': kappa, 'F_max': F_max, 'rho': rho, 'u_crit': u_crit,
        'zeta': zeta, 'delta_F': delta_F, 'alpha_Y': alpha_Y,
        'zeta_L': zeta_L, 'delta_L': delta_L, 'L_max': L_max,
        'u_func': make_policy_func(u0, kappa_u, eta_u, A_target)
    }
    default_params.update(params_override)
    
    # Time span
    t_span = (0, T_years)
    t_eval = np.arange(0, T_years + dt_eval, dt_eval)
    
    # Solve ODE
    sol = solve_ivp(industrial_odes, t_span, initial_conditions, t_eval=t_eval,
                    args=(default_params,), method='RK45', rtol=1e-4)
    
    # Extract results
    t = sol.t
    K, A, R, L, F = sol.y
    # Compute derived variables
    D = np.zeros_like(t)
    E = np.zeros_like(t)
    Y = np.zeros_like(t)
    u_t = np.zeros_like(t)
    for i in range(len(t)):
        u = default_params['u_func'](t[i], A[i], R[i])
        u_t[i] = u
        D[i] = 1.0 / (1.0 + default_params['psi'] * (1 - u) * np.exp(-default_params['xi_D'] * A[i]))
        E[i] = (A[i] * (1 - R[i])) / (1.0 + default_params['omega'] * np.exp(-default_params['eta_E'] * K[i]))
        Y[i] = (max(K[i], 0)**default_params['alpha_Y']) * (max(A[i] * L[i], 0)**(1-default_params['alpha_Y'])) * D[i] * E[i]
    
    return {'t': t, 'K': K, 'A': A, 'R': R, 'L': L, 'F': F,
            'D': D, 'E': E, 'Y': Y, 'u': u_t, 'name': name}

# -------------------------------
# Define three scenarios
# -------------------------------

# Plantation (Mexico-like): low initial policy stringency, weak institutions
scenario_plantation = {
    'name': 'Plantation (Mexico-like)',
    'params': {'nu': 0.05, 'mu': 0.12},  # higher rent-seeking generation, moderate decay
    'u0': 0.20,
    'initial': [20.0, 0.10, 0.30, 0.5, 30.0]   # K, A, R, L, F
}

# Stagnation (Malaysia-like): moderate policy but high capture, weak institutions
scenario_stagnation = {
    'name': 'Stagnation (Malaysia-like)',
    'params': {'nu': 0.03, 'mu': 0.10},  # low decay rate -> high persistent rent-seeking
    'u0': 0.50,
    'initial': [30.0, 0.20, 0.60, 1.0, 40.0]
}

# Success (East Asia-like): high initial stringency, strong institutions
scenario_success = {
    'name': 'Success (East Asia-like)',
    'params': {'nu': 0.15, 'mu': 0.08},  # high decay, low generation
    'u0': 0.70,
    'initial': [25.0, 0.15, 0.20, 0.8, 35.0]
}

# -------------------------------
# Run simulations
# -------------------------------
results = []
for scenario in [scenario_plantation, scenario_stagnation, scenario_success]:
    res = run_scenario(scenario['name'], scenario['params'], scenario['u0'], scenario['initial'])
    results.append(res)

# -------------------------------
# Plotting
# -------------------------------
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
variables = [
    ('A', 'Technological capability (A)', 0, 1),
    ('R', 'Rent-seeking / capture (R)', 0, 1),
    ('D', 'Domestic value retention (D)', 0, 1),
    ('E', 'Export competitiveness (E)', 0, 2),
    ('u', 'Policy stringency (u)', 0, 1),
    ('Y', 'Manufacturing GDP (Y)', 0, None)
]

for idx, (var, label, ymin, ymax) in enumerate(variables):
    row, col = divmod(idx, 3)
    ax = axes[row, col]
    for res in results:
        ax.plot(res['t'], res[var], linewidth=2, label=res['name'])
    ax.set_title(label)
    ax.set_xlabel('Years')
    ax.grid(True, linestyle='--', alpha=0.6)
    if ymax:
        ax.set_ylim(ymin, ymax)
    else:
        ax.set_ylim(bottom=0)
    ax.legend()

plt.tight_layout()
plt.savefig('industrial_development_scenarios.png', dpi=150)
plt.show()

# Also plot FDI and capital stock
fig2, axes2 = plt.subplots(1, 2, figsize=(12, 5))
for res in results:
    axes2[0].plot(res['t'], res['F'], linewidth=2, label=res['name'])
    axes2[1].plot(res['t'], res['K'], linewidth=2, label=res['name'])
axes2[0].set_title('FDI Stock (F)')
axes2[0].set_xlabel('Years')
axes2[0].grid(True)
axes2[0].legend()
axes2[1].set_title('Capital Stock (K)')
axes2[1].set_xlabel('Years')
axes2[1].grid(True)
axes2[1].legend()
plt.tight_layout()
plt.savefig('fdi_capital_stocks.png', dpi=150)
plt.show()

# -------------------------------
# Print final values summary
# -------------------------------
print("\n" + "="*70)
print("FINAL VALUES AFTER 40 YEARS")
print("="*70)
for res in results:
    t_last = -1
    print(f"\n{res['name']}:")
    print(f"  Technology (A)     : {res['A'][t_last]:.3f}")
    print(f"  Rent-seeking (R)   : {res['R'][t_last]:.3f}")
    print(f"  Value retention (D): {res['D'][t_last]:.3f}")
    print(f"  Export comp. (E)   : {res['E'][t_last]:.3f}")
    print(f"  Policy (u)         : {res['u'][t_last]:.3f}")
    print(f"  GDP (Y)            : {res['Y'][t_last]:.1f} billion USD")
    print(f"  Capital (K)        : {res['K'][t_last]:.1f} billion USD")
    print(f"  FDI stock (F)      : {res['F'][t_last]:.1f} billion USD")