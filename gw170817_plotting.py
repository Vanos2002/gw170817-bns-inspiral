"""
Animation of the GW170817-like binary neutron star inspiral produced by gw170817_magnetic.cpp

Model: 3PN EOB dynamics with resummed (2PN) tides, 3.5PN + 1PN-tidal flux + magnetic dipole-dipole interaction.
Shows: trajectories, spin axes, magnetic axes and dipole magnetic field lines of both neutron stars
(the field lines co-rotate with each star and follow the spin precession).

Usage:  python gw170817_plotting.py [gw170817_orbit.csv]
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# ----------------------------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------------------------
FILE = sys.argv[1] if len(sys.argv) > 1 else "gw170817_orbit.csv"
NUM_FRAMES = 3000                   # frames are spaced uniformly in ORBITAL PHASE -> same smoothness for every orbit
FPS = 60
TRAIL_ORBITS = 3                    # length of the trajectory trail in orbits (None = full trajectory)
FIELD_SHELLS = (1.4, 2.2, 3.2)      # field line apex distances in units of the stellar radius
N_AZIMUTH = 4                       # field lines per shell (azimuths around the magnetic axis)
ARROW_LEN = 6.0                     # length of spin / magnetic axis arrows (M)
SAVE_AS = None                      # e.g. "gw170817.mp4" (needs ffmpeg) or "gw170817.gif"


# ----------------------------------------------------------------------------------------------
# Load data
# ----------------------------------------------------------------------------------------------
def read_params(fname):
    with open(fname) as f:
        line = f.readline().lstrip("#").split()
    return {k: float(v) for k, v in (item.split("=") for item in line)}


def load(fname):
    try:
        import pandas as pd
        return pd.read_csv(fname, comment="#", header=None).to_numpy()
    except ImportError:
        return np.loadtxt(fname, delimiter=",")


par = read_params(FILE)
data = load(FILE)
t, phi = data[:, 0], data[:, 1]
X1, V1 = data[:, 2:5], data[:, 5:8]
X2, V2 = data[:, 8:11], data[:, 11:14]
S1, S2 = data[:, 14:17], data[:, 17:20]
MH1, MH2 = data[:, 20:23], data[:, 23:26]

R1, R2 = par["R1"], par["R2"]
T0 = par["time_unit_s"]
L0_km = par["length_unit_km"]

# Frame indices: uniform in orbital phase
frame_idx = np.searchsorted(phi, np.linspace(phi[0], phi[-1], NUM_FRAMES)).clip(0, len(t) - 1)

# ----------------------------------------------------------------------------------------------
# Dipole field line template (in the frame where the magnetic axis is z):  r = L sin^2(theta)
# each line runs from the stellar surface (north) to the surface (south)
# ----------------------------------------------------------------------------------------------
def field_line_template(R, shells, n_az, n_pts=60):
    lines = []
    for Lk in shells:
        L = Lk * R
        th0 = np.arcsin(np.sqrt(R / L))
        th = np.linspace(th0, np.pi - th0, n_pts)
        rr = L * np.sin(th) ** 2
        for ph in np.linspace(0, 2 * np.pi, n_az, endpoint=False):
            lines.append(np.column_stack((rr * np.sin(th) * np.cos(ph),
                                          rr * np.sin(th) * np.sin(ph),
                                          rr * np.cos(th))))
    return np.array(lines)          # (n_lines, n_pts, 3)


def body_frame(mh, s):
    """Rotation matrix with columns (e1, e2, mh); e1 is locked to the spin axis -> pattern co-rotates."""
    e1 = np.cross(s, mh)
    if np.linalg.norm(e1) < 1e-10:                      # magnetic axis parallel to spin
        e1 = np.cross(mh, [1.0, 0.0, 0.0] if abs(mh[0]) < 0.9 else [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(mh, e1)
    return np.column_stack((e1, e2, mh))


tmpl1 = field_line_template(R1, FIELD_SHELLS, N_AZIMUTH)
tmpl2 = field_line_template(R2, FIELD_SHELLS, N_AZIMUTH)

# ----------------------------------------------------------------------------------------------
# Figure
# ----------------------------------------------------------------------------------------------
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection="3d")

pad = max(FIELD_SHELLS) * max(R1, R2) + 1
allx = np.concatenate((X1, X2))
lo, hi = allx.min(axis=0) - pad, allx.max(axis=0) + pad
ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
ax.set_box_aspect(hi - lo)          # equal scaling -> undistorted field lines
ax.set_xlabel("X (M)"); ax.set_ylabel("Y (M)"); ax.set_zlabel("Z (M)")
ax.set_title("GW170817-like BNS inspiral: EOB + resummed tides + 3.5PN flux + magnetic dipoles")

traj1, = ax.plot([], [], [], lw=0.8, color="tab:red", alpha=0.6, label="NS 1 (%.2f M$_\\odot$)" % (par["m1"] * par["M_total_solar"]))
traj2, = ax.plot([], [], [], lw=0.8, color="tab:blue", alpha=0.6, label="NS 2 (%.2f M$_\\odot$)" % (par["m2"] * par["M_total_solar"]))
ns1, = ax.plot([], [], [], "o", color="tab:red", markersize=12)
ns2, = ax.plot([], [], [], "o", color="tab:blue", markersize=12)
fl1 = [ax.plot([], [], [], lw=0.7, color="darkorange", alpha=0.8)[0] for _ in tmpl1]
fl2 = [ax.plot([], [], [], lw=0.7, color="teal", alpha=0.8)[0] for _ in tmpl2]
fl1[0].set_label("B field lines NS 1"); fl2[0].set_label("B field lines NS 2")
ax.plot([], [], [], color="k", label="spin axis")
ax.plot([], [], [], color="magenta", label="magnetic axis")
info = ax.text2D(0.0, 0.02, "", transform=ax.transAxes, family="monospace", fontsize=9, va="bottom")
ax.legend(loc="upper right", fontsize=8)

arrows = []


def drawframe(f):
    global arrows
    i = frame_idx[f]

    j = 0 if TRAIL_ORBITS is None else np.searchsorted(phi, phi[i] - 2 * np.pi * TRAIL_ORBITS)
    step = max(1, (i - j) // 3000)  # keep at most ~3000 trail points
    for line, X in ((traj1, X1), (traj2, X2)):
        line.set_data(X[j:i + 1:step, 0], X[j:i + 1:step, 1])
        line.set_3d_properties(X[j:i + 1:step, 2])
    for dot, X in ((ns1, X1), (ns2, X2)):
        dot.set_data([X[i, 0]], [X[i, 1]])
        dot.set_3d_properties([X[i, 2]])

    # Field lines
    for lines, tmpl, X, MH, S in ((fl1, tmpl1, X1, MH1, S1), (fl2, tmpl2, X2, MH2, S2)):
        rot = body_frame(MH[i], S[i])
        pts = tmpl @ rot.T + X[i]
        for line, p in zip(lines, pts):
            line.set_data(p[:, 0], p[:, 1])
            line.set_3d_properties(p[:, 2])

    # Spin (black) and magnetic (magenta) axes
    for a in arrows:
        a.remove()
    arrows = []
    for X, S, MH in ((X1, S1, MH1), (X2, S2, MH2)):
        arrows.append(ax.quiver(*X[i], *S[i], color="k", length=ARROW_LEN, normalize=True))
        arrows.append(ax.quiver(*X[i], *MH[i], color="magenta", length=ARROW_LEN, normalize=True))

    # Physical info
    r = np.linalg.norm(X1[i] - X2[i])
    omega = np.linalg.norm(np.cross(X1[i] - X2[i], V1[i] - V2[i])) / r**2
    status = "CONTACT (r = R1 + R2)" if f == NUM_FRAMES - 1 else ""
    info.set_text(
        f"t            = {t[i] * T0 * 1e3:9.2f} ms\n"
        f"t to contact = {(t[-1] - t[i]) * T0 * 1e3:9.2f} ms\n"
        f"separation   = {r * L0_km:9.1f} km\n"
        f"f_GW         = {omega / (np.pi * T0):9.1f} Hz\n"
        f"GW cycles    = {phi[i] / np.pi:9.1f}\n"
        f"Lambda_tilde = {par.get('Lambda_tilde', 0):9.1f}\n"
        f"B_surface    = {par['B1_gauss']:.1e} G, {par['B2_gauss']:.1e} G\n"
        f"{status}"
    )
    return [traj1, traj2, ns1, ns2, info, *fl1, *fl2, *arrows]


anim = FuncAnimation(fig, drawframe, frames=NUM_FRAMES, interval=1000 // FPS, repeat=False)

if SAVE_AS:
    anim.save(SAVE_AS, fps=FPS, dpi=120)
else:
    plt.show()
