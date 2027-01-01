"""
Slow-motion view of the last orbits of the GW170817-like binary, on a warped sheet of spacetime.

Reads the orbit written by gw170817_magnetic.cpp and shows, without spin / magnetic axes or field lines:

  * Curved sheet: height = HEIGHT * (Phi + WAVE_GAIN * h), where
        Phi = Newtonian potential of both stars (uniform spheres, so the wells have a smooth bottom)
        h   = 2 mu x / rho * cos 2(phi_ret - azimuth),  the leading-order h_+ radiated into the orbital plane,
              evaluated at the retarded time t - rho, so the crests form the real outgoing spiral.
    The sheet is a visual aid (like the usual "rubber sheet"), not an exact embedding of the spacetime metric.
    The waves are much weaker than the wells, so they are enlarged by WAVE_GAIN.

  * Tidally stretched stars, leading order (Newtonian fluid star):
        R(theta) = R_A [1 + eps_A P2(cos theta)],  eps_A = (1 + 2 k2_A) (m_B/m_A) (R_A/r)^3,
        k2_A = (3/2) Lambda_A (m_A/R_A)^5,         theta measured from the line joining the stars.
    This is the true size of the effect unless --tide-gain is changed.

The simulation stops at contact (r = R1 + R2), so the animation does too: what follows (the merged, oscillating
remnant) needs numerical relativity and is not shown.

Usage:  python gw170817_spacetime.py [gw170817_orbit.csv]                          # interactive window (drag to rotate)
        python gw170817_spacetime.py --save media/gw170817_spacetime.mp4           # video (needs ffmpeg)
        python gw170817_spacetime.py --orbits 4 --seconds 20                       # slower
"""
import argparse
import os
import time as clock
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.colors import LinearSegmentedColormap, to_rgb

ap = argparse.ArgumentParser(description=__import__("__main__").__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("file", nargs="?", default="gw170817_orbit.csv")
ap.add_argument("--save", metavar="OUT", help="write the animation to OUT instead of opening a window")
ap.add_argument("--orbits", type=float, default=8, help="show the final N orbits (default 8)")
ap.add_argument("--seconds", type=float, default=14, help="playing time of those orbits (default 14)")
ap.add_argument("--fps", type=int, default=60)
ap.add_argument("--dpi", type=int, default=120)
ap.add_argument("--wave-gain", type=float, default=10, help="enlargement of the gravitational waves (default 10)")
ap.add_argument("--tide-gain", type=float, default=1, help="enlargement of the tidal stretching (default 1 = real)")
ap.add_argument("--grid", type=int, default=None,
                help="sheet resolution; lower = faster (default 211 for videos, 151 in the window)")
args = ap.parse_args()
args.grid = args.grid or (211 if args.save else 151)

EXTENT = 48.0           # half-width of the sheet (M)
HEIGHT = 32.0           # vertical scale of the sheet
HOLD_S = 2.0            # seconds to hold the last frame

# ----------------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------------
with open(args.file) as f:
    par = {k: float(v) for k, v in (item.split("=") for item in f.readline().lstrip("#").split())}
try:
    import pandas as pd
    data = pd.read_csv(args.file, comment="#", header=None).to_numpy()
except ImportError:
    data = np.loadtxt(args.file, delimiter=",")

t, phi = data[:, 0], data[:, 1]
X1, X2 = data[:, 2:5], data[:, 8:11]
sep, vel = X1 - X2, data[:, 5:8] - data[:, 11:14]
r = np.linalg.norm(sep, axis=1)
omega = np.linalg.norm(np.cross(sep, vel), axis=1) / r**2
azimuth = np.unwrap(np.arctan2(sep[:, 1], sep[:, 0]))
m1, m2, R1, R2 = par["m1"], par["m2"], par["R1"], par["R2"]
mu = m1 * m2
xpn = omega ** (2 / 3)
T0, L0_km = par["time_unit_s"], par["length_unit_km"]

# Frames: uniform in orbital phase, so every orbit (also the last, fastest one) lasts equally long on screen
n_move = max(2, int(args.seconds * args.fps))
phi_f = np.linspace(max(phi[0], phi[-1] - 2 * np.pi * args.orbits), phi[-1], n_move)
t_f = np.interp(phi_f, phi, t)
slowdown = (1 / args.fps) / np.maximum(np.gradient(t_f) * T0, 1e-12)      # screen time / real time
NUM_FRAMES = n_move + int(HOLD_S * args.fps)


def at(time, y):
    return np.interp(time, t, y)


# ----------------------------------------------------------------------------------------------
# Physics shown
# ----------------------------------------------------------------------------------------------
def potential(d, m, R):
    """Newtonian potential of a uniform sphere, inside and outside."""
    return np.where(d < R, -m / (2 * R) * (3 - (d / R) ** 2), -m / np.maximum(d, R))


def sheet_height(x, y, time, p1, p2):
    well = potential(np.hypot(x - p1[0], y - p1[1]), m1, R1) + potential(np.hypot(x - p2[0], y - p2[1]), m2, R2)
    rho = np.hypot(x, y)
    ret = time - rho
    s = np.clip((rho - 9) / 14, 0, 1)
    fade = s * s * (3 - 2 * s)                                 # the wave is only defined away from the binary
    h = 2 * mu * at(ret, xpn) / np.maximum(rho, 1) * np.cos(2 * (at(ret, azimuth) - np.arctan2(y, x)))
    wave = -args.wave_gain * fade * h
    return HEIGHT * (well + wave), HEIGHT * wave


def tidal_eps(mA, mB, RA, LambdaA, sepn):
    k2 = 1.5 * LambdaA * (mA / RA) ** 5
    return args.tide_gain * (1 + 2 * k2) * mB / mA * (RA / sepn) ** 3


th, ps = np.meshgrid(np.linspace(0, np.pi, 61), np.linspace(0, 2 * np.pi, 91), indexing="ij")


def star_mesh(centre, R, eps, n):
    """Sphere stretched along the unit vector n (in the orbital plane)."""
    rad = R * (1 + eps * (1.5 * np.cos(th) ** 2 - 0.5))
    a, b, c = rad * np.cos(th), rad * np.sin(th) * np.cos(ps), rad * np.sin(th) * np.sin(ps)
    return centre[0] + a * n[0] + b * n[1], centre[1] + a * n[1] - b * n[0], centre[2] + c


# ----------------------------------------------------------------------------------------------
# Figure
# ----------------------------------------------------------------------------------------------
plt.style.use("dark_background")
fig = plt.figure(figsize=(12, 8), facecolor="black")

rng = np.random.default_rng(170817)                             # static star background
sky = fig.add_axes([0, 0, 1, 1], zorder=-1)
sky.axis("off")
sky.set_xlim(0, 1); sky.set_ylim(0, 1)
tint = rng.choice([[.75, .85, 1], [1, 1, 1], [1, .9, .75]], 900)
sky.scatter(rng.random(900), rng.random(900), s=0.2 + 2.5 * rng.power(0.3, 900) ** 2, linewidths=0,
            c=np.column_stack((tint, 0.25 + 0.75 * rng.power(0.4, 900))))

# The scene is projected here and drawn as flat meshes: about 10x faster than matplotlib's 3D axes
ax = fig.add_axes([0, 0, 1, 1])
ax.axis("off")
ax.set_xlim(-60, 60); ax.set_ylim(-44, 36)
CAMERA = {"azim": -60.0, "elev": 48.0}
DISTANCE = 190.0        # camera distance (M)
MIN_ELEV = 15.0         # lowest viewing angle when rotating (degrees)


def camera_axes():
    a, e = np.radians(CAMERA["azim"]), np.radians(CAMERA["elev"])
    return (np.array([-np.sin(a), np.cos(a), 0]),
            np.array([-np.sin(e) * np.cos(a), -np.sin(e) * np.sin(a), np.cos(e)]),
            np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)]))       # right, up, towards camera


def project(x, y, z):
    right, up, out = camera_axes()
    scale = DISTANCE / (DISTANCE - (x * out[0] + y * out[1] + z * out[2]))
    return (x * right[0] + y * right[1]) * scale, (x * up[0] + y * up[1] + z * up[2]) * scale


title = fig.text(0.5, 0.95, "GW170817-like binary: the last orbits on curved spacetime", ha="center", fontsize=15)
info = fig.text(0.03, 0.05, "", family="monospace", fontsize=10, va="bottom")
fig.text(0.97, 0.05, f"sheet: gravitational potential\nwaves enlarged ×{args.wave_gain:g}, "
         + ("stars' stretching to scale" if args.tide_gain == 1 else f"stretching ×{args.tide_gain:g}"),
         ha="right", va="bottom", fontsize=9, color="0.7")
final = fig.text(0.5, 0.89, "", ha="center", fontsize=13, color="#ffd27f")

# Sheet: small cells, with every few rows / columns drawn brighter as a grid line; fades out towards the rim
q = np.linspace(-EXTENT, EXTENT, args.grid)
GX, GY = np.meshgrid(q, q)
line = np.arange(args.grid) % round(args.grid / 35) == 0
GRID = (line[:, None] | line[None, :])[..., None]
RIM = np.clip((EXTENT - np.hypot(GX, GY)) / (0.25 * EXTENT), 0, 1)
CMAP = LinearSegmentedColormap.from_list("sheet", ["#ffe9a8", "#ff8a4c", "#b03a8c", "#4a2f9c", "#1c2f7a", "#16245c"])
artists = []
drawn = {}


def draw_mesh(x, y, z, rgba, zorder):
    px, py = project(x, y, z)
    artists.append(ax.pcolormesh(px, py, rgba[:-1, :-1], shading="flat", antialiased=False, zorder=zorder))


def draw_star(centre, R, eps, n, color, zorder):
    x, y, z = star_mesh(centre, R, eps, n)
    P = np.stack((x, y, z), axis=-1)
    normal = np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1))
    normal[[0, -1]] = P[[0, -1]] - np.asarray(centre)              # poles of the mesh
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    normal *= np.sign(np.sum(normal * (P - np.asarray(centre)), axis=-1, keepdims=True))     # outward
    right, up, out = camera_axes()
    light = -0.45 * right + 0.65 * up + 0.61 * out
    lit = np.clip(normal @ (light / np.linalg.norm(light)), 0, 1)[..., None]
    rgb = np.array(to_rgb(color)) * (0.25 + 0.8 * lit) + 0.45 * lit**25
    facing = (normal @ out > -0.08)[..., None]                     # hide the far side
    draw_mesh(x, y, z, np.concatenate((np.clip(rgb, 0, 1), facing), axis=-1), zorder)


def drawframe(k):
    k = min(k, n_move - 1)
    scene = (k, CAMERA["azim"], CAMERA["elev"])
    if scene == drawn.get("scene"):                              # final hold: redraw only if the view is rotated
        return artists
    drawn["scene"] = scene
    for a in artists:
        a.remove()
    artists.clear()

    time = t_f[k]
    p1 = np.array([at(time, X1[:, i]) for i in range(3)])
    p2 = np.array([at(time, X2[:, i]) for i in range(3)])
    s = np.hypot(*(p1 - p2)[:2])
    n = (p1 - p2)[:2] / s

    Z, wave = sheet_height(GX, GY, time, p1, p2)
    depth = np.clip((Z - wave) / (0.4 * HEIGHT) + 1, 0, 1) ** 1.6        # colour: depth of the well ...
    col = CMAP(depth)[..., :3]
    w = np.clip(wave / 1.6, -1, 1)[..., None]                     # ... with wave crests bright, troughs dark
    col = np.where(w > 0, col + w * (np.array([0.35, 0.85, 1.0]) - col) * 0.75, col * (1 + 0.7 * w))
    col = np.where(GRID, col + 0.33 * (1 - col), col)
    rgba = np.dstack((np.clip(col, 0, 1), RIM))
    az = np.radians(CAMERA["azim"])                               # paint from far to near
    order = np.s_[::(1 if np.sin(az) > 0 else -1), ::(1 if np.cos(az) > 0 else -1)]
    draw_mesh(GX[order], GY[order], Z[order], rgba[order], zorder=1)

    # Stars move in the orbital plane z = 0 and the sheet dips well below them, so from any view above the plane
    # (elevation >= MIN_ELEV) nothing of the sheet can hide them. The star nearer the camera is drawn last.
    view = np.array([np.cos(az), np.sin(az)])
    for p, R, eps, c in sorted(((p1, R1, tidal_eps(m1, m2, R1, par["Lambda1"], s), "#ff9a76"),
                                (p2, R2, tidal_eps(m2, m1, R2, par["Lambda2"], s), "#8fd0ff")),
                               key=lambda q: q[0][:2] @ view):
        draw_star((p[0], p[1], 0.0), R, eps, n, c, zorder=3 + len(artists))

    e1, e2 = tidal_eps(m1, m2, R1, par["Lambda1"], s), tidal_eps(m2, m1, R2, par["Lambda2"], s)
    info.set_text(f"time to contact  {(t[-1] - time) * T0 * 1e3:7.2f} ms\n"
                  f"separation       {s * L0_km:7.1f} km\n"
                  f"GW frequency     {at(time, omega) / (np.pi * T0):7.0f} Hz\n"
                  f"tidal stretch    {100 * e1:4.1f} % / {100 * e2:4.1f} %\n"
                  f"slow motion      {slowdown[k]:7.0f} x")
    final.set_text("Contact: the simulation ends here" if k == n_move - 1 else "")
    return artists


def run(drawframe):
    """Open the interactive window, or write the video if --save is given."""
    def frames_by_clock():
        """Interactive playback keeps the intended speed: frames are skipped if drawing cannot keep up."""
        start = clock.perf_counter()
        while (k := int((clock.perf_counter() - start) * args.fps)) < NUM_FRAMES:
            yield k

    def on_drag(event, last={}):
        if event.button == 1 and "x" in last:
            CAMERA["azim"] -= 0.3 * (event.x - last["x"])
            CAMERA["elev"] = np.clip(CAMERA["elev"] - 0.3 * (event.y - last["y"]), MIN_ELEV, 89)
        last.update(x=event.x, y=event.y)

    if not args.save:
        fig.canvas.mpl_connect("motion_notify_event", on_drag)
    anim = FuncAnimation(fig, drawframe, frames=NUM_FRAMES if args.save else frames_by_clock,
                         interval=1000 // args.fps if args.save else 30, repeat=not args.save, cache_frame_data=False,
                         init_func=lambda: artists)
    if args.save:
        os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
        opts = {} if args.save.endswith(".gif") else dict(
            extra_args=["-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "25"])
        anim.save(args.save, writer="pillow" if args.save.endswith(".gif") else "ffmpeg", fps=args.fps, dpi=args.dpi,
                  progress_callback=lambda i, n: print(f"\rframe {i + 1}/{n}", end="", flush=True), **opts)
        print(f"\nsaved {args.save}")
    else:
        plt.show()


if __name__ == "__main__":
    run(drawframe)
