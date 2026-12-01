"""
Simulazione: massa attaccata a una molla (fissata nell'origine) soggetta alla gravità.

    m x'' = -k x
    m z'' = -k z + m g        (asse z orientato verso il BASSO)

Il programma:
  1. integra numericamente le equazioni con Runge-Kutta 4 (senza usare la soluzione esatta);
  2. le confronta con la soluzione analitica trovata con l'equazione caratteristica:
        x(t) = x0 cos(wt) + (vx0/w) sin(wt)
        z(t) = mg/k + (z0 - mg/k) cos(wt) + (vz0/w) sin(wt)
  3. mostra un'animazione della massa nel piano xz, i grafici x(t), z(t)
     e l'energia totale (che deve restare costante).

Uso:
    python simulazione_oscillatore.py            # mostra l'animazione
    python simulazione_oscillatore.py --salva    # salva anche oscillatore.gif

Requisiti: numpy, matplotlib  (pip install numpy matplotlib)
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

# ---------------------------------------------------------------------------
# PARAMETRI (modificali liberamente)
# ---------------------------------------------------------------------------
m = 0.5      # massa [kg]
k = 20.0     # costante elastica [N/m]
g = 9.81     # accelerazione di gravità [m/s^2]

x0, z0 = 0.30, 0.00     # posizione iniziale [m]   (z0 = 0: molla a riposo in verticale)
vx0, vz0 = 0.00, 0.60   # velocità iniziale [m/s]

T_TOT = 6.0   # durata della simulazione [s]
DT = 0.002    # passo di integrazione [s]

# ---------------------------------------------------------------------------
# GRANDEZZE DERIVATE
# ---------------------------------------------------------------------------
w = np.sqrt(k / m)        # pulsazione  omega = sqrt(k/m)
z_eq = m * g / k          # equilibrio in z = soluzione particolare  mg/k
T = 2 * np.pi / w         # periodo


# ---------------------------------------------------------------------------
# 1) SOLUZIONE NUMERICA (Runge-Kutta 4)
# ---------------------------------------------------------------------------
def derivate(stato):
    """Trasforma le due equazioni del 2° ordine in 4 equazioni del 1° ordine.
    stato = [x, z, vx, vz]  ->  [x', z', vx', vz']"""
    x, z, vx, vz = stato
    ax = -k / m * x            # da  m x'' = -k x
    az = -k / m * z + g        # da  m z'' = -k z + m g
    return np.array([vx, vz, ax, az])


def rk4(stato, dt):
    k1 = derivate(stato)
    k2 = derivate(stato + dt / 2 * k1)
    k3 = derivate(stato + dt / 2 * k2)
    k4 = derivate(stato + dt * k3)
    return stato + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


t = np.arange(0, T_TOT + DT, DT)
num = np.zeros((len(t), 4))
num[0] = [x0, z0, vx0, vz0]
for i in range(1, len(t)):
    num[i] = rk4(num[i - 1], DT)
x_num, z_num, vx_num, vz_num = num.T

# ---------------------------------------------------------------------------
# 2) SOLUZIONE ANALITICA (equazione caratteristica)
# ---------------------------------------------------------------------------
x_an = x0 * np.cos(w * t) + vx0 / w * np.sin(w * t)
z_an = z_eq + (z0 - z_eq) * np.cos(w * t) + vz0 / w * np.sin(w * t)

err_max = max(np.max(np.abs(x_num - x_an)), np.max(np.abs(z_num - z_an)))

# ---------------------------------------------------------------------------
# 3) ENERGIA  (z verso il basso => energia potenziale gravitazionale = -m g z)
# ---------------------------------------------------------------------------
E_cin = 0.5 * m * (vx_num**2 + vz_num**2)
E_el = 0.5 * k * (x_num**2 + z_num**2)
E_grav = -m * g * z_num
E_tot = E_cin + E_el + E_grav

print(f"omega = {w:.3f} rad/s   periodo T = {T:.3f} s   equilibrio z_eq = mg/k = {z_eq:.3f} m")
print(f"errore massimo |numerica - analitica| = {err_max:.2e} m")
print(f"variazione relativa dell'energia = {np.ptp(E_tot) / abs(E_tot[0]):.2e}")


# ---------------------------------------------------------------------------
# DISEGNO DELLA MOLLA (zig-zag dall'origine alla massa)
# ---------------------------------------------------------------------------
def molla(xa, za, xb, zb, spire=12, larghezza=0.025):
    d = np.array([xb - xa, zb - za])
    L = np.linalg.norm(d)
    if L < 1e-9:
        return np.array([xa, xb]), np.array([za, zb])
    u = d / L                    # direzione della molla
    n = np.array([-u[1], u[0]])  # direzione perpendicolare
    s = np.linspace(0, 1, 2 * spire + 3)
    off = np.zeros_like(s)
    off[2:-2] = larghezza * np.where(np.arange(len(s) - 4) % 2 == 0, 1, -1)
    px = xa + s * d[0] + off * n[0]
    pz = za + s * d[1] + off * n[1]
    return px, pz


# ---------------------------------------------------------------------------
# FIGURA
# ---------------------------------------------------------------------------
fig = plt.figure(figsize=(12, 7))
gs = fig.add_gridspec(3, 2, width_ratios=[1, 1.3])
ax_sim = fig.add_subplot(gs[:, 0])
ax_x = fig.add_subplot(gs[0, 1])
ax_z = fig.add_subplot(gs[1, 1], sharex=ax_x)
ax_E = fig.add_subplot(gs[2, 1], sharex=ax_x)

fig.suptitle(
    r"$m\ddot x=-kx,\quad m\ddot z=-kz+mg$" +
    f"     ($\\omega$ = {w:.2f} rad/s, T = {T:.2f} s, $z_{{eq}}$ = mg/k = {z_eq:.3f} m)",
    fontsize=12,
)

# --- pannello animazione nel piano xz ---
marg = 0.08
xmin, xmax = min(x_an.min(), 0) - marg, max(x_an.max(), 0) + marg
zmin, zmax = min(z_an.min(), 0) - marg, max(z_an.max(), 0) + marg
ax_sim.set_xlim(xmin, xmax)
ax_sim.set_ylim(zmax, zmin)          # asse z invertito: verso il basso
ax_sim.set_aspect("equal")
ax_sim.set_xlabel("x [m]")
ax_sim.set_ylabel("z [m]  (verso il basso)")
ax_sim.set_title("Moto nel piano xz")
ax_sim.grid(alpha=0.3)

ax_sim.plot(x_an, z_an, color="lightgray", lw=1, label="traiettoria (ellisse)")
ax_sim.plot(0, 0, marker="s", color="black", ms=8, label="aggancio molla")
ax_sim.plot(0, z_eq, marker="+", color="tab:red", ms=14, mew=2, label="equilibrio (0, mg/k)")
(linea_molla,) = ax_sim.plot([], [], color="tab:gray", lw=1.5)
(scia,) = ax_sim.plot([], [], color="tab:blue", lw=1.5, alpha=0.6)
(massa,) = ax_sim.plot([], [], "o", color="tab:blue", ms=16)
testo_t = ax_sim.text(0.03, 0.03, "", transform=ax_sim.transAxes)
ax_sim.legend(loc="upper right", fontsize=8)

# --- grafici x(t), z(t), E(t) ---
ax_x.plot(t, x_an, color="tab:orange", lw=3, alpha=0.5, label="analitica")
ax_x.plot(t, x_num, "--", color="tab:blue", lw=1.2, label="numerica (RK4)")
ax_x.axhline(0, color="tab:red", lw=0.8, ls=":")
ax_x.set_ylabel("x [m]")
ax_x.legend(loc="upper right", fontsize=8)
ax_x.grid(alpha=0.3)

ax_z.plot(t, z_an, color="tab:orange", lw=3, alpha=0.5, label="analitica")
ax_z.plot(t, z_num, "--", color="tab:blue", lw=1.2, label="numerica (RK4)")
ax_z.axhline(z_eq, color="tab:red", lw=0.8, ls=":", label="mg/k")
ax_z.invert_yaxis()
ax_z.set_ylabel("z [m]")
ax_z.legend(loc="upper right", fontsize=8)
ax_z.grid(alpha=0.3)

ax_E.plot(t, E_cin, label="cinetica", lw=1)
ax_E.plot(t, E_el + E_grav, label="potenziale (molla + gravità)", lw=1)
ax_E.plot(t, E_tot, color="black", lw=2, label="totale")
ax_E.set_xlabel("t [s]")
ax_E.set_ylabel("E [J]")
ax_E.legend(loc="upper right", fontsize=8)
ax_E.grid(alpha=0.3)

cursori = [a.axvline(0, color="black", lw=0.8) for a in (ax_x, ax_z, ax_E)]

fig.tight_layout()

# ---------------------------------------------------------------------------
# ANIMAZIONE
# ---------------------------------------------------------------------------
PASSO = 10                      # un frame ogni PASSO punti di integrazione
frames = range(0, len(t), PASSO)
LUNGH_SCIA = 300                # punti di scia


def aggiorna(i):
    xi, zi = x_num[i], z_num[i]
    linea_molla.set_data(*molla(0, 0, xi, zi))
    massa.set_data([xi], [zi])
    j0 = max(0, i - LUNGH_SCIA)
    scia.set_data(x_num[j0:i + 1], z_num[j0:i + 1])
    testo_t.set_text(f"t = {t[i]:.2f} s")
    for c in cursori:
        c.set_xdata([t[i], t[i]])
    return linea_molla, massa, scia, testo_t, *cursori


anim = FuncAnimation(fig, aggiorna, frames=frames, interval=DT * PASSO * 1000, blit=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--salva", action="store_true", help="salva l'animazione in oscillatore.gif")
    args = parser.parse_args()
    if args.salva:
        anim.save("oscillatore.gif", writer=PillowWriter(fps=int(1 / (DT * PASSO))))
        print("Salvato oscillatore.gif")
    plt.show()
