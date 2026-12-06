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
    ax.set_xlabel('Population')
    ax.set_ylabel('Time')
    ax.set_title(titles[i])
    ax.legend()

box = dict(facecolor='#f5e6c8', edgecolor='#c9a66b', linewidth=1.2) 

fig.subplots_adjust(top=0.84, bottom=0.22, left=0.06, right=0.98, wspace=0.22)  
fig.suptitle('Simulating... Zombie Apocalypse', fontsize=13, y=0.94, va='center', bbox=box)
param_text = f"Π={Π}   δ={δ}   α={α}   β={β}   ζ={ζ}   ρ={ρ}   c={c}   |   S₀={s0}  I₀={i0}  Z₀={z0}  R₀={r0}"
fig.text(0.5, 0.07, param_text, ha='center', va='center', fontsize=11, bbox=box)

plt.show()