import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

def SZR(t, x, Π,α,β,δ,ζ):
    s,z,r = x
    ds = Π - β*s*z - δ*s
    dz = β*s*z + ζ*r - α*s*z
    dr = δ*s + α*s*z - ζ*r
    return [ds, dz, dr]

def SIZR(t, x, Π,α,β,δ,ζ,ρ):
    s,i,z,r = x
    ds = Π - β*s*z - δ*s
    di = β*s*z - ρ*i - δ*i
    dz = ρ*i + ζ*r - α*s*z
    dr = δ*s + δ*i + α*s*z - ζ*r
    return [ds, di, dz, dr]

def SIZRwT(t, x, Π,α,β,δ,ζ,ρ,c):
    s,i,z,r = x
    ds = Π - β*s*z - δ*s + c*z
    di = β*s*z - ρ*i - δ*i
    dz = ρ*i + ζ*r - α*s*z - c*z
    dr = δ*s + δ*i + α*s*z - ζ*r
    return [ds, di, dz, dr]

Π = 0 #0.02
δ = 0 #0.001
α = 0.005
β = 0.0095
ζ = 0.5
ρ = 0.05 #0.05
c = 0.01 #0.01

p1 = Π,α,β,δ,ζ
p2 = Π,α,β,δ,ζ,ρ
p3 = Π,α,β,δ,ζ,ρ,c
params = [p1, p2, p3]

s0 = 500
i0 = 0
z0 = 1
r0 = 0
ic1 = [s0,z0,r0]
ic2 = [s0,i0,z0,r0]

t_spans = [(0,20), (0,125), (0,150)]
t_evals = [np.linspace(*t, 2000) for t in t_spans]

sols = []
fn = [SZR, SIZR, SIZRwT]
labels = {
    0: ['S', 'Z', 'R'],
    1: ['S', 'I', 'Z', 'R']
}
titles = ['SZR', 'SIZR', 'SIZR with Treatment']
colors = {
    0: ["#3957c2", '#6acca5', '#e04938'],
    1: ['#3957c2', '#e67d05', '#6acca5', '#e04938']
}
# Parameter / initial-condition text matched to what each model uses
model_param_text = [
    f"Π={Π}   δ={δ}   α={α}   β={β}   ζ={ζ}",                          # SZR
    f"Π={Π}   δ={δ}   α={α}   β={β}   ζ={ζ}   ρ={ρ}",                  # SIZR
    f"Π={Π}   δ={δ}   α={α}   β={β}   ζ={ζ}   ρ={ρ}   c={c}",          # SIZR w/ T
]
model_ic_text = [
    f"S₀={s0}  Z₀={z0}  R₀={r0}",                                       # SZR
    f"S₀={s0}  I₀={i0}  Z₀={z0}  R₀={r0}",                              # SIZR
    f"S₀={s0}  I₀={i0}  Z₀={z0}  R₀={r0}",                              # SIZR w/ T
]

# Get numeric/ivp solutions for systems
for i in range(3):
    init = ic1 if i == 0 else ic2
    sol = solve_ivp(
            fn[i], t_spans[i], init,
            args=params[i],
            t_eval=t_evals[i],
            rtol = 1e-9
        ).y
    sols.append(sol)

# Plot data for each model
fig = plt.figure(figsize=(16, 6))

for i in range(len(sols)):
    d = 0 if i == 0 else 1
    ax = fig.add_subplot(1,3,i+1) 
    for j in range(len(sols[i])):
        ax.plot(t_evals[i], sols[i][j], color=colors[d][j], label=labels[d][j])
    ax.set_xlabel('Time')
    ax.set_ylabel('Population')
    ax.set_title(titles[i])
    ax.legend()

box = dict(facecolor='#f5e6c8', edgecolor='#c9a66b', linewidth=1.2) 
fig.subplots_adjust(top=0.84, bottom=0.18, left=0.06, right=0.98, wspace=0.22)
fig.suptitle('Zombie Apocalypse (Baseline: Unexpected Outbreak)', fontsize=13, y=0.94, va='center', bbox=box)
shared_param_text = (f"Π={Π}   δ={δ}   α={α}   β={β}   ζ={ζ}   ρ={ρ}   c={c}"
                     f"   |   S₀={s0}  I₀={i0}  Z₀={z0}  R₀={r0}")
fig.text(0.5, 0.075, shared_param_text, ha='center', va='center', fontsize=10)
fig.text(0.5, 0.035, "ρ: SIZR models only   ·   c: treatment model only   ·   SZR has no I",
         ha='center', va='center', fontsize=8.5, style='italic', color='#5a4a2a')

# ======================= EXTRA SCENARIOS (round 1) ===================

# Each scenario: which model, its own parameters, initial state, time span.
# NOTE: dict order must match each function's argument order after (t, x):
#       SIZR   -> Π, α, β, δ, ζ, ρ
#       SIZRwT -> Π, α, β, δ, ζ, ρ, c
new_cases = [
    {   # Case A: humans win because bodies are destroyed (ζ = 0)
        'title': 'Case A: "Burn the Bodies"',
        'fn': SIZR,
        'pars': dict(Π=0, α=0.012, β=0.006, δ=0, ζ=0.0, ρ=0.2),
        'ic': [500, 0, 50, 0],          # 500 humans, 50 zombies
        't_span': (0, 100),
        'logy': False,
    },
    {   # Case B: long-run endemic outbreak with births, deaths and treatment
        'title': 'Case B: Endemic Outbreak with Treatment',
        'fn': SIZRwT,
        'pars': dict(Π=2, α=0.02, β=0.0095, δ=0.004, ζ=0.01, ρ=0.5, c=0.3),
        'ic': [500, 0, 1, 0],          # 500 humans, 1 zombie
        't_span': (0, 400),
        'logy': True,                  # R dwarfs the rest, so use a symlog y-axis
    },
]

# Second figure with one panel per new case, reusing labels/colors from above
fig2 = plt.figure(figsize=(14, 6))

for k, case in enumerate(new_cases):
    t_eval = np.linspace(*case['t_span'], 2000)
    y = solve_ivp(
            case['fn'], case['t_span'], case['ic'],
            args=tuple(case['pars'].values()),
            t_eval=t_eval,
            rtol=1e-9
        ).y

    ax = fig2.add_subplot(1, 2, k+1)
    for j in range(len(y)):
        ax.plot(t_eval, y[j], color=colors[1][j], label=labels[1][j])
    if case['logy']:
        ax.set_yscale('symlog', linthresh=1)   # linear near 0, log above 1
    par_text = "  ".join(f"{name}={val}" for name, val in case['pars'].items())
    ic_text = "S₀={}  I₀={}  Z₀={}  R₀={}".format(*case['ic'])
    ax.set_title(f"{case['title']}\n{par_text}\n{ic_text}", fontsize=9) 
    ax.set_xlabel('Time')
    ax.set_ylabel('Population')
    ax.legend()

fig2.subplots_adjust(top=0.80, bottom=0.12, left=0.07, right=0.98, wspace=0.22)
fig2.suptitle('Zombie Apocalypse (Alternate Scenarios)',
              fontsize=13, y=0.95, va='center', bbox=box)

# ======================= 3 MORE TREATMENT SCENARIOS ================

# All three use SIZRwT, so dict order is Π, α, β, δ, ζ, ρ, c
treatment_cases = [
    {   # Case C: cure rate above the ~β·S₀ threshold -> outbreak is reversed
        'title': 'Case C: "The Cure Works"',
        'pars': dict(Π=0, α=0.003, β=0.0095, δ=0, ζ=0.5, ρ=0.5, c=6),
        'ic': [500, 0, 50, 0],         # 50 zombies at the start
        't_span': (0, 100),
        'logy': False,
    },
    {   # Case D: zombies now surge instead of being cured away instantly
        'title': 'Case D: "Cure Too Slow"',
        'pars': dict(Π=0, α=0.003, β=0.0095, δ=0, ζ=0.5, ρ=0.5, c=0.3),
        'ic': [500, 0, 50, 0],          # 1 zombie at the start
        't_span': (0, 40),              # the outbreak now plays out within about 20 time units
        'logy': False,
    },
    {   # Case E: immigration + no resurrection -> crash, rebound, stable colony
        'title': 'Case E: "Frontier Colony"',
        'pars': dict(Π=5, α=0.005, β=0.0095, δ=0.002, ζ=0.0, ρ=0.5, c=0.5),
        'ic': [500, 0, 1, 0],
        't_span': (0, 300),
        'logy': True,                  # R grows without bound, so use symlog
    },
]

# Third figure: one panel per treatment scenario
fig3 = plt.figure(figsize=(18, 6))

for k, case in enumerate(treatment_cases):
    t_eval = np.linspace(*case['t_span'], 2000)
    y = solve_ivp(
            SIZRwT, case['t_span'], case['ic'],
            args=tuple(case['pars'].values()),
            t_eval=t_eval,
            rtol=1e-9
        ).y

    ax = fig3.add_subplot(1, 3, k+1)
    for j in range(len(y)):
        ax.plot(t_eval, y[j], color=colors[1][j], label=labels[1][j])
    if case['logy']:
        ax.set_yscale('symlog', linthresh=1)
    par_text = "  ".join(f"{name}={val}" for name, val in case['pars'].items())
    ic_text = "S₀={}  I₀={}  Z₀={}  R₀={}".format(*case['ic'])
    ax.set_title(f"{case['title']}\n{par_text}\n{ic_text}", fontsize=9)
    ax.set_xlabel('Time')
    ax.set_ylabel('Population')
    ax.legend()

fig3.subplots_adjust(top=0.80, bottom=0.12, left=0.05, right=0.98, wspace=0.22)
fig3.suptitle('Zombie Apocalypse (Treatment Model Scenarios)',
              fontsize=13, y=0.95, va='center', bbox=box)

# ======================= ONE PAGE PER ORIGINAL MODEL ===============
# Re-plots the data already in `sols` 

for i in range(len(sols)):
    d = 0 if i == 0 else 1
    fig_m, ax_m = plt.subplots(figsize=(9, 6))
    for j in range(len(sols[i])):
        ax_m.plot(t_evals[i], sols[i][j], color=colors[d][j], label=labels[d][j])
    ax_m.set_xlabel('Time')
    ax_m.set_ylabel('Population')
    ax_m.legend(loc='center left')
    ax_m.text(0.97, 0.55,                                   # (x, y) in axes coords: 0.97 = right side, 0.55 = just above middle
              f"{titles[i]}\n{model_param_text[i]}\n{model_ic_text[i]}",
              transform=ax_m.transAxes, ha='right', va='center', multialignment='center',
              fontsize=9.5, linespacing=1.6, bbox=box)
    fig_m.tight_layout()
    fig_m.set_label(f'{titles[i]}')

# ===========================================================================

# ======================== SAVE EVERY FIGURE AS A PDF ===============
import re
from pathlib import Path

# Folder of this script (falls back to the current folder in a notebook/REPL)
out_dir = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()

for num in plt.get_fignums():                       # every figure created above
    f = plt.figure(num)
    sup = f.get_suptitle() if hasattr(f, 'get_suptitle') else (f._suptitle.get_text() if f._suptitle else '')
    title = sup or f.get_label() or f'figure_{num}'     
    safe = re.sub(r'[\\/:*?"<>|]', '', title)       # strip characters illegal in filenames
    safe = re.sub(r'\s+', ' ', safe).strip()        # collapse newlines/extra spaces
    f.savefig(out_dir / f'{safe}.pdf', bbox_inches='tight')
    print(f'Saved: {out_dir / (safe + ".pdf")}')
# ========================================================================

plt.show()