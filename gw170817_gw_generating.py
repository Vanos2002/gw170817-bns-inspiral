"""
Gravitational waveform h_+, h_x of the GW170817-like binary neutron star inspiral computed by gw170817_magnetic.cpp

The orbit is NOT re-integrated here: it is read from the C++ output, so the waveform automatically carries every
effect included in the dynamics there:
    3PN EOB conservative dynamics, 2PN resummed tides (Lambda_1, Lambda_2), leading-order spin-orbit coupling,
    radiation reaction from the 3.5PN (tails) + 1PN tidal flux, Newtonian magnetic dipole-dipole force and torques.

Waveform: quadrupole formula evaluated on the actual (EOB-coordinate) trajectory
    h_ij^TT = (2/R) d^2 I_ij^TT / dt^2,   I_ij = mu x^i x^j   (relative orbit, G = c = 1)
    d^2 I_ij / dt^2 = mu (2 v^i v^j + x^i a^j + a^i x^j)
    h_+ = (P.I''.P - Q.I''.Q) / R,   h_x = 2 P.I''.Q / R
with the observer at inclination iota from the initial orbital angular momentum (z axis) and (P, Q) the usual
polarisation basis. The PHASE therefore contains all the PN / tidal / spin / magnetic physics of the orbit; the
AMPLITUDE is the leading (Newtonian, quadrupole) order (a "restricted" waveform), as in 3_5PN_gw_generating.py,
but without the Newtonian time-to-coalescence formula: here it follows the real orbit up to contact.
Orbital-plane precession (spin-orbit, magnetic torques) enters through the geometry automatically.

Usage:  python gw170817_gw_generating.py [gw170817_orbit.csv] [comparison.csv] [--save-plots DIR]
    the optional second file (e.g. a run with tides switched off:  ./gw170817_magnetic 1e12 pp.csv 0)
    is overlaid, both aligned at contact, to show the tidal dephasing.
    --save-plots DIR writes the figures as DIR/gw170817_waveform.png and DIR/gw170817_waveform_zoom.png
    instead of opening windows.
"""
import argparse
import os
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.integrate import cumulative_trapezoid

plt.rcParams["xtick.labelsize"] = 15
plt.rcParams["ytick.labelsize"] = 15
mpl.rcParams["agg.path.chunksize"] = 100000

# ----------------------------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------------------------
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("file", nargs="?", default="gw170817_orbit.csv")
ap.add_argument("compare", nargs="?", default=None)
ap.add_argument("--compare-label", default=None, help="legend label of the comparison run (default: its file name)")
ap.add_argument("--save-plots", metavar="DIR", default=None, help="save the figures as PNGs in DIR")
args = ap.parse_args()

FILE = args.file
COMPARE = args.compare
COMPARE_LABEL = args.compare_label or (os.path.basename(COMPARE) if COMPARE else None)

D_MPC = 40.0            # distance to NGC 4993 (GW170817 host galaxy), Mpc
IOTA_DEG = 151.0        # inclination (LVC + EM counterpart: theta_JN ~ 151 deg; > 90 deg -> L points away from us)
PHI_OBS_DEG = 0.0       # azimuth of the observer
ZOOM_S = 0.10           # length of the zoomed window before contact (s)
FS_EXPORT = 16384       # sample rate of the exported waveform (Hz), LIGO's native rate
EXPORT_AS = None        # e.g. "gw170817_waveform.csv" -> columns tau_s, t_s, h_plus, h_cross (uniform sampling)

MPC_KM = 3.085677581e19


# ----------------------------------------------------------------------------------------------
# Load data written by gw170817_magnetic.cpp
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


def gw_flux_over_mu(x, nu, m1, m2, lambda1, lambda2):
    """3.5PN point-particle flux (with tails) + 1PN tidal flux, identical to gw_flux_over_mu() in the C++ code."""
    n, n2, n3, pi, gE = nu, nu**2, nu**3, np.pi, 0.5772156649015329
    pp = (1.0 + (-1247 / 336 - 35 / 12 * n) * x + 4 * pi * x**1.5
          + (-44711 / 9072 + 9271 / 504 * n + 65 / 18 * n2) * x**2
          + (-8191 / 672 - 583 / 24 * n) * pi * x**2.5
          + (6643739519 / 69854400 + 16 / 3 * pi**2 - 1712 / 105 * gE - 856 / 105 * np.log(16 * x)
             + (-134543 / 7776 + 41 / 48 * pi**2) * n - 94403 / 3024 * n2 - 775 / 324 * n3) * x**3
          + (-16285 / 504 + 214745 / 1728 * n + 193385 / 3024 * n2) * pi * x**3.5)

    def tidal(chi, lam):
        lh = lam * x**5
        return (6 * (3 - 2 * chi) / chi * lh
                + (-704 - 1803 * chi + 4501 * chi**2 - 2170 * chi**3) / (28 * chi) * x * lh)

    return 32 / 5 * nu * x**5 * (pp + tidal(m1, lambda1) + tidal(m2, lambda2))


def compute(fname):
    par = read_params(fname)
    d = load(fname)
    t = d[:, 0]
    x = d[:, 2:5] - d[:, 8:11]                  # relative position  x1 - x2
    v = d[:, 5:8] - d[:, 11:14]                 # relative (coordinate) velocity
    S1, S2 = d[:, 14:17], d[:, 17:20]

    m1, m2 = par["m1"], par["m2"]
    M = m1 + m2
    mu, nu = m1 * m2 / M, m1 * m2 / M**2
    T0, L0_km = par["time_unit_s"], par["length_unit_km"]

    # Acceleration of the relative orbit from the stored velocities (2nd-order, non-uniform steps)
    a = np.gradient(v, t, axis=0, edge_order=2)

    # Second time derivative of the mass quadrupole (trace part drops out of the TT projection)
    I2 = mu * (2 * v[:, :, None] * v[:, None, :] + x[:, :, None] * a[:, None, :] + a[:, :, None] * x[:, None, :])

    # Observer direction and polarisation basis
    io, po = np.radians(IOTA_DEG), np.radians(PHI_OBS_DEG)
    P = np.array([np.cos(io) * np.cos(po), np.cos(io) * np.sin(po), -np.sin(io)])
    Q = np.array([-np.sin(po), np.cos(po), 0.0])
    R_code = D_MPC * MPC_KM / L0_km             # distance in code units (G M / c^2)
    h_plus = (P @ I2 @ P - Q @ I2 @ Q) / R_code
    h_cross = 2 * (P @ I2 @ Q) / R_code

    # Orbital quantities
    r = np.linalg.norm(x, axis=1)
    L = np.cross(x, v)
    omega = np.linalg.norm(L, axis=1) / r**2
    xpn = (M * omega) ** (2 / 3)
    f_gw = omega / (np.pi * T0)
    phi_orb = d[:, 1]
    Lhat = L / np.linalg.norm(L, axis=1)[:, None]

    # Restricted (leading-order) amplitude for a check: |h| = 4 mu x / R * angular factor
    amp_LO = 4 * mu * xpn / R_code

    # Radiated energy from the same flux that drives the C++ radiation reaction
    lam1, lam2 = par["Lambda1"] * m1**5, par["Lambda2"] * m2**5
    flux = mu * gw_flux_over_mu(xpn, nu, m1, m2, lam1, lam2)            # dE/dt in units of M c^2 / (G M / c^3)
    E_rad = cumulative_trapezoid(flux, t, initial=0.0)                  # in units of M c^2

    return dict(par=par, t=t, t_s=t * T0, tau=(t[-1] - t) * T0, r=r, r_km=r * L0_km, phi=phi_orb,
                f_gw=f_gw, h_plus=h_plus, h_cross=h_cross, amp_LO=amp_LO, Lhat=Lhat, S1=S1, S2=S2,
                E_rad=E_rad, flux=flux, M=M, mu=mu, nu=nu, T0=T0, L0_km=L0_km)


W = compute(FILE)
C = compute(COMPARE) if COMPARE else None
par = W["par"]

# ----------------------------------------------------------------------------------------------
# Summary
# ----------------------------------------------------------------------------------------------
M_sun_erg = 1.98847e33 * 2.99792458e10**2
E_tot_erg = W["E_rad"][-1] * par["M_total_solar"] * M_sun_erg
iota = np.radians(IOTA_DEG)
print(f"GW170817-like BNS: m1 = {W['par']['m1'] * par['M_total_solar']:.2f}, "
      f"m2 = {W['par']['m2'] * par['M_total_solar']:.2f} Msun, Lambda_tilde = {par['Lambda_tilde']:.1f}, "
      f"B = {par['B1_gauss']:.1e} G")
print(f"observer: D = {D_MPC:.0f} Mpc, iota = {IOTA_DEG:.0f} deg")
print(f"initial separation      : {W['r_km'][0]:.1f} km   (f_GW = {W['f_gw'][0]:.1f} Hz)")
print(f"contact separation      : {W['r_km'][-1]:.1f} km   (f_GW = {W['f_gw'][-1]:.1f} Hz)")
print(f"duration                : {W['tau'][0]:.4f} s")
print(f"GW cycles               : {W['phi'][-1] / np.pi:.1f}")
print(f"peak |h|                : {np.max(np.hypot(W['h_plus'], W['h_cross'])):.3e}")
print(f"radiated energy         : {E_tot_erg:.3e} erg  ({100 * W['E_rad'][-1]:.3f} % of M c^2)")
# check: quadrupole amplitude on the real orbit vs. restricted leading-order amplitude 4 mu x / R
amp_num = np.hypot(W["h_plus"] / ((1 + np.cos(iota)**2) / 2), W["h_cross"] / np.cos(iota))
k = slice(len(amp_num) // 10, -len(amp_num) // 10)
print(f"quadrupole / (4 mu x/R)   : {np.median(amp_num[k] / W['amp_LO'][k]):.4f}  (=1 for a circular Kepler orbit)")
if C is not None:
    print(f"comparison ({COMPARE}): Lambda_tilde = {C['par']['Lambda_tilde']:.1f}, "
          f"duration {C['tau'][0]:.4f} s, GW cycles {C['phi'][-1] / np.pi:.1f}, contact f_GW {C['f_gw'][-1]:.1f} Hz")


# ----------------------------------------------------------------------------------------------
# GW plots: h_+, h_x (time to contact tau on the x axis, 0 on the right, as in 3_5PN_gw_generating.py)
# ----------------------------------------------------------------------------------------------
def tau_axis(ax, tmax):
    ax.set_xlim(tmax, 0)
    ax.set_xlabel(r"$\tau$ (s)", fontsize=18)
    ax.grid(True, alpha=0.4)


# Full waveform
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(W["tau"], W["h_plus"], color="darkblue", lw=0.8, label=r"$h_+$")
ax.plot(W["tau"], W["h_cross"], color="red", lw=0.8, alpha=0.8, label=r"$h_\times$")
ax.set_ylabel("Strain", fontsize=18)
ax.set_title(f"GW170817-like waveform, D = {D_MPC:.0f} Mpc, $\\iota$ = {IOTA_DEG:.0f}°", fontsize=16)
ax.legend(fontsize=15, loc="upper left"); tau_axis(ax, W["tau"][0])
fig.tight_layout()
fig_full = fig

# Zoom into the last ZOOM_S seconds, with the comparison run (tidal dephasing) if given
fig, ax = plt.subplots(figsize=(12, 5))
m = W["tau"] <= ZOOM_S
ax.plot(W["tau"][m], W["h_plus"][m], color="darkblue", lw=2, label=r"$h_+$")
if C is None:
    ax.plot(W["tau"][m], W["h_cross"][m], color="red", lw=2, alpha=0.8, label=r"$h_\times$")
else:                                                   # h_x left out so the h_+ dephasing stays readable
    mc = C["tau"] <= ZOOM_S
    ax.plot(C["tau"][mc], C["h_plus"][mc], color="tab:orange", lw=1.5, ls="--", label=r"$h_+$ " + COMPARE_LABEL)
ax.set_ylabel("Strain", fontsize=18)
ax.set_title(f"Last {ZOOM_S * 1e3:.0f} ms before contact", fontsize=16)
ax.legend(fontsize=15, loc="upper left"); tau_axis(ax, ZOOM_S)
fig.tight_layout()
fig_zoom = fig

# ----------------------------------------------------------------------------------------------
# Optional export on a uniform time grid (e.g. for matched filtering / FFTs)
# ----------------------------------------------------------------------------------------------
if EXPORT_AS:
    ts = np.arange(W["t_s"][0], W["t_s"][-1], 1.0 / FS_EXPORT)
    hp, hc = np.interp(ts, W["t_s"], W["h_plus"]), np.interp(ts, W["t_s"], W["h_cross"])
    np.savetxt(EXPORT_AS, np.column_stack((W["t_s"][-1] - ts, ts, hp, hc)), delimiter=",",
               header=f"D_Mpc={D_MPC} iota_deg={IOTA_DEG} fs={FS_EXPORT}\ntau_s,t_s,h_plus,h_cross")
    print(f"waveform written to {EXPORT_AS} ({len(ts)} samples at {FS_EXPORT} Hz)")

if args.save_plots:
    os.makedirs(args.save_plots, exist_ok=True)
    for fig, name in ((fig_full, "gw170817_waveform.png"), (fig_zoom, "gw170817_waveform_zoom.png")):
        fig.savefig(os.path.join(args.save_plots, name), dpi=110)
        print(f"saved {os.path.join(args.save_plots, name)}")
else:
    plt.show()
