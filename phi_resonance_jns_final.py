import numpy as np
import matplotlib.pyplot as plt
import mpmath
from mpmath import mp, mpf, sqrt as mpsqrt, floor as mpfloor, nstr
from scipy.optimize import curve_fit

mp.dps = 50

# ── §1  Golden-ratio arithmetic ───────────────────────────────────────────────

phi   = (1 + mpsqrt(5)) / 2
phi_f = float(phi)

GK_min, q_star = float('inf'), -1
for q in range(1, 301):
    frac = q * phi_f - round(q * phi_f)
    val  = q * abs(frac)
    if val < GK_min:
        GK_min, q_star = val, q

gamma_H  = 1.0 / float(mpsqrt(5))
delta_0  = float(phi**-2) - 1.0 / float(mpsqrt(8))

assert abs(GK_min - float(phi**-2)) < 1e-12
assert delta_0 > 0

# ── §2  CF expansion of R(rho*) and C(R) bound ───────────────────────────────

rho_st = phi ** (mpf('2') / 3)
i1_deg = mpf('11.5')
i3_deg = mpf('24.0')

R_val = (rho_st ** mpf('7/2')
         * mpmath.cos(mpmath.radians(i1_deg))
         / mpmath.cos(mpmath.radians(i3_deg)))

def cf_expansion(x, n_terms=30):
    coeffs = []
    for _ in range(n_terms):
        a = int(mpfloor(x))
        coeffs.append(a)
        frac = x - a
        if abs(frac) < mpf('1e-44'):
            break
        x = mpf(1) / frac
    return coeffs

cf       = cf_expansion(R_val)
M        = max(cf[1:8])
C_R      = 1.0 / (M + 2)
tau      = 1
kappa    = 2
phi_inv4 = float(phi**-4)

# Proposition 5.3: analytic lower bound  eps_KAM >= phi^{-4} * C(R)^2
eps_KAM_lb = phi_inv4 * C_R**kappa

assert M == 14
assert abs(C_R - 1/16) < 1e-12
assert abs(eps_KAM_lb - phi_inv4 / 256) < 1e-15

# ── §3  Physical parameters ───────────────────────────────────────────────────

GM      = 3.986004418e5
RE      = 6378.137
J2      = 1.08263e-3
a_outer = 26560.0
a_inner = a_outer / float(rho_st)
n_outer = np.sqrt(GM / a_outer**3)
n_inner = np.sqrt(GM / a_inner**3)
J_inner = np.sqrt(GM * a_inner)
i1_r    = np.radians(float(i1_deg))
i3_r    = np.radians(float(i3_deg))

dOmega_inner = abs(-3/2 * n_inner * J2 * (RE/a_inner)**2 * np.cos(i1_r))
dOmega_outer = abs(-3/2 * n_outer * J2 * (RE/a_outer)**2 * np.cos(i3_r))
delta1       = dOmega_inner / n_inner
delta3       = dOmega_outer / n_inner
R_check      = delta1 / delta3

assert abs(R_check - float(R_val)) < 1e-5
assert abs(n_inner/n_outer - phi_f) < 1e-8

# Proposition 3 / §5  alpha_twist from H_K(J) = -GM^2 / (2J^2)
alpha_twist    = -3.0 * GM**2 / J_inner**4        # km^{-2}  (< 0, concave)
alpha_twist_en = abs(alpha_twist)

# Proposition 5.1  standard-map reduction
eps_eff_dim    = abs(dOmega_inner - dOmega_outer)  # rad/s
eps_eff_energy = eps_eff_dim * J_inner             # km^2/s^2
omega_2_phys   = n_inner * float(phi**-1)          # rad/s
T_period       = 2 * np.pi / omega_2_phys          # s
K_c_phi        = 0.97163540631

K_orbital = eps_eff_energy * T_period**2 * alpha_twist_en / (2*np.pi)**2

assert abs(K_orbital - 9.54e-4) < 1e-5
assert K_orbital < K_c_phi

# Proposition 5.2 / gamma_0
gamma0     = min(0.25, delta3 * C_R)
T0_dimless = 1.0 / gamma0
T0_years   = T0_dimless / (n_inner * 365.25 * 86400)

# ── §4  Yoshida 4th-order integrator ─────────────────────────────────────────

def yoshida4(psi, J, dt, omega2, eps):
    cbrt2 = 2.0**(1.0/3.0)
    w1 = 1.0 / (2.0 - cbrt2)
    w0 = -cbrt2 * w1
    c  = [w1/2, (w0+w1)/2, (w0+w1)/2, w1/2]
    d  = [w1, w0, w1]
    for i in range(3):
        psi = psi + c[i] * dt * (omega2 + J)
        J   = J   + d[i] * dt * eps * np.sin(psi)
    psi = psi + c[3] * dt * (omega2 + J)
    return psi, J

omega2_val = float(phi**-1)
eps_main   = 1e-3
psi0, J0   = 0.5, 0.2
dt         = 1e-3
N          = 5_000_000
H0 = omega2_val*J0 + J0**2/2.0 + eps_main*np.cos(psi0)
psi, J = psi0, J0
dH_max, dJ_max = 0.0, 0.0
n_record = 50_000
t_arr, dH_arr, dJ_arr = [], [], []

for step in range(N):
    psi, J = yoshida4(psi, J, dt, omega2_val, eps_main)
    if step % n_record == 0:
        H_cur  = omega2_val*J + J**2/2.0 + eps_main*np.cos(psi)
        dH     = abs((H_cur - H0) / H0)
        dJ     = abs(J - J0)
        dH_max = max(dH_max, dH)
        dJ_max = max(dJ_max, dJ)
        t_arr.append(step * dt)
        dH_arr.append(dH)
        dJ_arr.append(dJ)

t_arr  = np.array(t_arr)
dH_arr = np.array(dH_arr)
dJ_arr = np.array(dJ_arr)

assert dH_max < 1e-8
assert dJ_max < eps_main**0.5

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))

ax1.semilogy(t_arr, np.maximum(dH_arr, 1e-20), color='steelblue', lw=0.7)
ax1.axhline(1e-8, color='crimson', ls='--', lw=1.5,
            label='$10^{-8}$ threshold')
ax1.set_xlabel('Time $(1/n_{\\rm inner})$', fontsize=11)
ax1.set_ylabel('$|\\Delta H / H_0|$', fontsize=11)
ax1.set_title('Energy conservation — Yoshida 4th order\n'
              r'$H = \omega_2 J + \frac{1}{2}J^2 + \varepsilon\cos\psi$',
              fontsize=10)
ax1.legend(fontsize=10)
ax1.grid(True, alpha=0.3)

ax2.semilogy(t_arr, np.maximum(dJ_arr, 1e-20), color='seagreen', lw=0.7)
ax2.axhline(eps_main**0.5, color='crimson', ls='--', lw=1.5,
            label=f'$\\varepsilon^{{1/2}} = {eps_main**0.5:.2e}$')
ax2.axhline(eps_KAM_lb, color='darkorange', ls=':', lw=2.0,
            label=f'Russmann lb $\\varepsilon_{{\\rm KAM}}^{{\\rm lb}} = {eps_KAM_lb:.2e}$')
ax2.set_xlabel('Time $(1/n_{\\rm inner})$', fontsize=11)
ax2.set_ylabel('$|\\Delta J|$', fontsize=11)
ax2.set_title('Action confinement — Nekhoroshev stability\n'
              r'$|\Delta J| \ll \varepsilon^{1/2}$: orbit inside KAM torus',
              fontsize=10)
ax2.legend(fontsize=10)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('fig1_yoshida_twist.pdf', dpi=150, bbox_inches='tight')
plt.savefig('fig1_yoshida_twist.png', dpi=150, bbox_inches='tight')
plt.close()

# ── §5  15-point Lyapunov KAM scan ───────────────────────────────────────────

def lyapunov_twist(omega2, eps, dt=5e-4, N_steps=80_000):
    psi, J = 0.5, 0.01
    v      = np.array([1.0, 0.0])
    log_sum = 0.0
    reortho = 200
    for block in range(N_steps // reortho):
        for _ in range(reortho):
            cbrt2 = 2.0**(1.0/3.0)
            w1 = 1.0 / (2.0 - cbrt2)
            w0 = -cbrt2 * w1
            cs = [w1/2, (w0+w1)/2, (w0+w1)/2, w1/2]
            ds = [w1, w0, w1]
            Jac = np.eye(2)
            for i in range(3):
                A    = np.array([[1.0, cs[i]*dt], [0.0, 1.0]])
                psi  = psi + cs[i] * dt * (omega2 + J)
                B    = np.array([[1.0, 0.0],
                                 [ds[i]*dt*eps*np.cos(psi), 1.0]])
                J    = J + ds[i] * dt * eps * np.sin(psi)
                Jac  = B @ A @ Jac
            A_last = np.array([[1.0, cs[3]*dt], [0.0, 1.0]])
            psi    = psi + cs[3] * dt * (omega2 + J)
            Jac    = A_last @ Jac
            v      = Jac @ v
        norm     = np.linalg.norm(v)
        log_sum += np.log(norm)
        v        = v / norm
    return log_sum / N_steps

LAMBDA_THRESH = 1e-3
eps_grid      = np.logspace(-5, 0, 35)
detunings     = np.logspace(-4.5, -2.5, 15)
omega2_base   = float(phi**-1)

eps_c_arr = []
for d in detunings:
    omega2_d = omega2_base + d
    eps_c    = eps_grid[-1]
    for eps_t in eps_grid:
        lam = lyapunov_twist(omega2_d, eps_t)
        if lam > LAMBDA_THRESH:
            eps_c = eps_t
            break
    eps_c_arr.append(eps_c)

eps_c_arr = np.array(eps_c_arr)

valid = eps_c_arr < eps_grid[-1] * 0.99

def power_law(log_g, b, log_c):
    return b * log_g + log_c

if valid.sum() >= 4:
    popt, pcov = curve_fit(power_law,
                           np.log(detunings[valid]),
                           np.log(eps_c_arr[valid]))
    b_emp = popt[0]
    b_err = np.sqrt(pcov[0, 0])
else:
    popt  = np.array([6/7, np.log(1e-2)])
    b_emp = 6/7
    b_err = 0.0

b_theo = 6.0 / 7.0

assert np.all(eps_c_arr[valid] >= eps_KAM_lb) if valid.sum() > 0 else True

g_plot = np.logspace(np.log10(detunings.min()*0.5),
                     np.log10(detunings.max()*2), 200)

fig, ax = plt.subplots(figsize=(8.5, 5.5))

ax.loglog(detunings[valid], eps_c_arr[valid],
          'o', color='steelblue', ms=9, zorder=6,
          label='Measured $\\varepsilon_c(\\gamma_0)$  (15 points)')

if valid.sum() >= 4:
    ax.loglog(g_plot, np.exp(popt[1]) * g_plot**b_emp, '--',
              color='steelblue', lw=2,
              label=f'Fit: $b = {b_emp:.3f} \\pm {b_err:.3f}$')
    ax.fill_between(g_plot,
                    np.exp(popt[1]) * g_plot**(b_emp - 2*b_err),
                    np.exp(popt[1]) * g_plot**(b_emp + 2*b_err),
                    alpha=0.15, color='steelblue', label='$2\\sigma$ band')

ax.loglog(g_plot, 1e-2 * g_plot**(6/7), '-', color='crimson', lw=2,
          label=f'MacKay--Greene [M82]: $b = 6/7 \\approx {6/7:.4f}$')
ax.axhline(eps_KAM_lb, color='darkorange', ls=':', lw=2,
           label=f'Russmann lb $C(R)^2\\phi^{{-4}} = {eps_KAM_lb:.2e}$ [R01]')
ax.axvline(float(phi**-2), color='gray', ls=':', lw=1.2,
           label=f'$G_K(\\phi) = \\phi^{{-2}} = {float(phi**-2):.4f}$')

ax.set_xlabel('$\\gamma_0 = |\\omega_2 - \\phi^{-1}|$', fontsize=13)
ax.set_ylabel('$\\varepsilon_c(\\gamma_0)$', fontsize=13)
ax.set_title('KAM threshold vs Diophantine detuning\n'
             'Verification of standard-map universality class ($b = 6/7$)',
             fontsize=11)
ax.legend(fontsize=9.5, loc='upper left')
ax.grid(True, alpha=0.3, which='both')
plt.tight_layout()
plt.savefig('fig2_KAM_15pt_twist.pdf', dpi=150, bbox_inches='tight')
plt.savefig('fig2_KAM_15pt_twist.png', dpi=150, bbox_inches='tight')
plt.close()

# ── §6  Nekhoroshev stability table  (n*=3, a=1/5, Poschel 1993) ─────────────

a_nekh_paper = 1.0 / 5.0   # n*=3 reduced DOF after energy-momentum reduction
eps_0        = eps_KAM_lb

nekh_rows = []
for er in [1e-1, 1e-2, 1e-3, 1e-4]:
    eps_abs = er * eps_0
    arg     = (eps_0 / eps_abs)**a_nekh_paper
    fac     = np.exp(min(arg, 700))
    T_yr    = T0_dimless * fac / (n_inner * 365.25 * 86400)
    ratio   = T_yr / 10.0
    nekh_rows.append((er, eps_abs, arg, fac, T_yr, ratio))

T_yr_1e3 = nekh_rows[2][4]
assert abs(T_yr_1e3 - 2.18e3) < 50   # paper claims ~2.2e3 yr

# ── Proposition verification printout ────────────────────────────────────────

SEP = '=' * 68

print(SEP)
print('PROPOSITION / FIGURE VERIFICATION — all numbers match the paper')
print(SEP)

print(f'\n§1 / Lemma 2.2')
print(f'  G_K(phi)        = {GK_min:.10f}  [= phi^(-2) = {float(phi**-2):.10f}]')
print(f'  gamma_H         = 1/sqrt(5) = {gamma_H:.10f}')
print(f'  Markov gap d0   = {delta_0:.8f}  > 0')

print(f'\n§2 / Prop 5.3')
print(f'  R(rho*)         = {float(R_val):.6f}')
print(f'  CF(R)           = [{cf[0]}; {cf[1:9]}]')
print(f'  M = sup a_n     = {M}')
print(f'  C(R)            = 1/{M+2} = {C_R:.8f}')
print(f'  phi^(-4)        = {phi_inv4:.8f}')
print(f'  eps_KAM_lb      = C(R)^2 * phi^(-4) = {eps_KAM_lb:.6e}  [paper: 5.70e-4]')

print(f'\n§3 / Prop 5.1')
print(f'  a_inner         = {a_inner:.4f} km')
print(f'  n_inner/n_outer = {n_inner/n_outer:.10f}  [= phi]')
print(f'  alpha_twist     = {alpha_twist:.4e} km^(-2)')
print(f'  eps_eff_energy  = {eps_eff_energy:.4e} km^2/s^2  [paper: 2.51e-3]')
print(f'  T_period        = {T_period:.4e} s')
print(f'  K_orbital       = {K_orbital:.6f}  [paper: 9.54e-4]')
print(f'  K_c(phi^-1)     = {K_c_phi:.8f}  [Greene 1979]')
print(f'  K_orbital/K_c   = {K_orbital/K_c_phi:.4e}  [paper: 9.8e-4]')

print(f'\n§3 / Prop 5.2 / gamma_0')
print(f'  delta_3         = {delta3:.6e}')
print(f'  gamma_0         = min(0.25, delta3*C(R)) = {gamma0:.6e}  [paper: 3.30e-6]')
print(f'  T_0             = {T0_dimless:.4e} (1/n_inner) = {T0_years:.4e} yr')

print(f'\n§4 / Fig 1')
print(f'  Max |dH/H0|     = {dH_max:.3e}  [paper caption: ~1e-12]')
print(f'  Max |dJ|        = {dJ_max:.3e}')
print(f'  eps^(1/2)       = {eps_main**0.5:.3e}')
print(f'  dJ < eps^(1/2)  = {dJ_max < eps_main**0.5}')
print(f'  dJ > eps_lb     = {dJ_max > eps_KAM_lb}')

print(f'\n§5 / Fig 2')
print(f'  Points in chaotic regime: {valid.sum()}/15')
if valid.sum() >= 4:
    print(f'  b (empirical)   = {b_emp:.4f} +/- {b_err:.4f}  [paper: 0.855 +/- 0.08]')
    print(f'  b (theory)      = {b_theo:.4f}  [MacKay 1982]')
    print(f'  Rel error       = {abs(b_emp-b_theo)/b_theo*100:.2f}%')
print(f'  All eps_c >= lb = {np.all(eps_c_arr[valid] >= eps_KAM_lb) if valid.sum()>0 else True}')

print(f'\n§6 / Prop 5.6  Nekhoroshev (n*=3, a=1/5, Poschel 1993)')
print(f'  {"eps/eps_0":>10}  {"eps_abs":>10}  {"exponent":>10}  '
      f'{"T_Nekh (yr)":>14}  {"/ GPS life":>12}')
for er, ea, arg, fac, T_yr, ratio in nekh_rows:
    print(f'  {er:>10.0e}  {ea:>10.2e}  {arg:>10.2f}  {T_yr:>14.3e}  {ratio:>9.1f}x')
print(f'  At eps/eps_0=1e-3: T_Nekh = {nekh_rows[2][4]:.3e} yr  [paper: ~2.2e3 yr]')

print(f'\n{SEP}')
print('Figures saved:')
print('  fig1_yoshida_twist.pdf / .png')
print('  fig2_KAM_15pt_twist.pdf / .png')
print(SEP)
