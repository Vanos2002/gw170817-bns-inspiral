"""
Animation of the GW170817-like binary neutron star inspiral produced by gw170817_magnetic.cpp

Model: 3PN EOB dynamics with resummed (2PN) tides, 3.5PN + 1PN-tidal flux + magnetic dipole-dipole interaction.
Shows: trajectories, spin axes, magnetic axes and dipole magnetic field lines of both neutron stars
(the field lines co-rotate with each star and follow the spin precession).

Usage:  python gw170817_plotting.py [gw170817_orbit.csv]                       # interactive window
        python gw170817_plotting.py --save media/gw170817.mp4                  # render a video (needs ffmpeg)
        python gw170817_plotting.py --save media/gw170817_preview.gif \
               --frames 320 --fps 20 --dpi 60 --last-orbits 10                 # short GIF of the final orbits
"""
import argparse
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# ----------------------------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------------------------
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("file", nargs="?", default="gw170817_orbit.csv")
ap.add_argument("--save", metavar="OUT", help="write the animation to OUT (.mp4 needs ffmpeg, .gif uses Pillow)")
ap.add_argument("--frames", type=int, default=3000, help="number of frames (default 3000)")
ap.add_argument("--fps", type=int, default=60, help="frames per second (default 60)")
ap.add_argument("--dpi", type=int, default=120, help="resolution of the saved file (default 120)")
ap.add_argument("--last-orbits", type=float, default=None, help="animate only the final N orbits")
args = ap.parse_args()

FILE = args.file
NUM_FRAMES = args.frames            # frames are spaced uniformly in ORBITAL PHASE -> same smoothness for every orbit
FPS = args.fps
TRAIL_ORBITS = 3                    # length of the trajectory trail in orbits (None = full trajectory)
FIELD_SHELLS = (1.4, 2.2, 3.2)      # field line apex distances in units of the stellar radius
N_AZIMUTH = 4                       # field lines per shell (azimuths around the magnetic axis)
ARROW_LEN = 6.0                     # length of spin / magnetic axis arrows (M)
SAVE_AS = args.save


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
phi_start = phi[0] if args.last_orbits is None else max(phi[0], phi[-1] - 2 * np.pi * args.last_orbits)
frame_idx = np.searchsorted(phi, np.linspace(phi_start, phi[-1], NUM_FRAMES)).clip(0, len(t) - 1)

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
plt.style.use("dark_background")
fig = plt.figure(figsize=(10, 8), facecolor="black")

# Starfield: rendered ONCE into a single RGB image (off-screen), then shown as a plain picture behind the
# transparent 3D axes. Drawing 1000+ scatter points and a smoothed glow on every redraw made rotation sluggish.
def render_starfield(w_px, h_px, n_stars=1200, seed=170817):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    rng = np.random.default_rng(seed)
    f = Figure(figsize=(w_px / 100, h_px / 100), dpi=100, facecolor="black")
    FigureCanvasAgg(f)
    a = f.add_axes([0, 0, 1, 1]); a.set_xlim(0, 1); a.set_ylim(0, 1); a.axis("off")
    gx, gy = np.meshgrid(np.linspace(0, 1, 300), np.linspace(0, 1, 300))
    glow = np.exp(-((gy - 0.35 - 0.3 * gx) / 0.12) ** 2)         # faint diagonal "Milky Way" band
    a.imshow(glow, extent=(0, 1, 0, 1), origin="lower", cmap="magma", alpha=0.25, vmin=0, vmax=2.5,
             interpolation="bicubic", aspect="auto")
    sx, sy = rng.random(n_stars), rng.random(n_stars)
    mag = rng.power(0.3, n_stars)                                  # mostly faint stars, a few bright ones
    tint = np.array([[0.75, 0.85, 1.0], [1.0, 1.0, 1.0], [1.0, 0.9, 0.75]])[rng.integers(0, 3, n_stars)]
    a.scatter(sx, sy, s=0.2 + 6 * mag**2, c=np.column_stack((tint, 0.3 + 0.7 * mag)), linewidths=0)
    bright = mag > 0.97                                            # soft halos around the brightest stars
    a.scatter(sx[bright], sy[bright], s=60 * mag[bright], c="white", alpha=0.08, linewidths=0)
    f.canvas.draw()
    return np.asarray(f.canvas.buffer_rgba()).copy()      # uint8 RGBA: no per-draw conversion


class Backdrop(matplotlib.artist.Artist):
    """Pastes a pre-rendered RGBA image straight onto the canvas: no resampling or colour conversion per redraw.
    Re-renders only when the window size changes."""
    def __init__(self):
        super().__init__()
        self.set_zorder(-10)
        self._img, self._size = None, None

    def draw(self, renderer):
        size = (int(renderer.width), int(renderer.height))
        if size != self._size:
            self._img, self._size = render_starfield(*size)[::-1], size     # flip: draw_image origin is bottom-left
        gc = renderer.new_gc()
        renderer.draw_image(gc, 0, 0, self._img)
        gc.restore()


fig.add_artist(Backdrop())

ax = fig.add_subplot(111, projection="3d")
ax.set_facecolor((0, 0, 0, 0))
for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
    axis.set_pane_color((0, 0, 0, 0))                              # transparent panes -> stars show through
    axis._axinfo["grid"].update(color=(1, 1, 1, 0.08), linewidth=0.5)
    axis.line.set_color((1, 1, 1, 0.3))

pad = max(FIELD_SHELLS) * max(R1, R2) + 1
allx = np.concatenate((X1, X2))
lo, hi = allx.min(axis=0) - pad, allx.max(axis=0) + pad
ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
ax.set_box_aspect(hi - lo)          # equal scaling -> undistorted field lines
ax.set_xlabel("X (M)"); ax.set_ylabel("Y (M)"); ax.set_zlabel("Z (M)")
ax.set_title("GW170817-like BNS inspiral: EOB + resummed tides + 3.5PN flux + magnetic dipoles")

traj1, = ax.plot([], [], [], lw=0.8, color="#ff6b6b", alpha=0.7, label="NS 1 (%.2f M$_\\odot$)" % (par["m1"] * par["M_total_solar"]))
traj2, = ax.plot([], [], [], lw=0.8, color="#6bb8ff", alpha=0.7, label="NS 2 (%.2f M$_\\odot$)" % (par["m2"] * par["M_total_solar"]))
ns1, = ax.plot([], [], [], "o", color="#ff8c66", markersize=12, markeredgecolor="#ffe0d0", markeredgewidth=1.5)
ns2, = ax.plot([], [], [], "o", color="#7fc8ff", markersize=12, markeredgecolor="#e0f2ff", markeredgewidth=1.5)
fl1 = [ax.plot([], [], [], lw=0.7, color="#ffb347", alpha=0.75)[0] for _ in tmpl1]
fl2 = [ax.plot([], [], [], lw=0.7, color="#40e0d0", alpha=0.75)[0] for _ in tmpl2]
fl1[0].set_label("B field lines NS 1"); fl2[0].set_label("B field lines NS 2")
ax.plot([], [], [], color="white", label="spin axis")
ax.plot([], [], [], color="magenta", label="magnetic axis")
info = ax.text2D(0.0, 0.02, "", transform=ax.transAxes, family="monospace", fontsize=9, va="bottom")
ax.legend(loc="upper right", fontsize=8, facecolor=(0, 0, 0, 0.5), edgecolor=(1, 1, 1, 0.2))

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
        arrows.append(ax.quiver(*X[i], *S[i], color="white", length=ARROW_LEN, normalize=True))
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
    import os
    os.makedirs(os.path.dirname(SAVE_AS) or ".", exist_ok=True)
    progress = lambda k, n: print(f"\rframe {k + 1}/{n}", end="", flush=True)
    if SAVE_AS.endswith(".gif"):
        import shutil, subprocess, tempfile
        if shutil.which("ffmpeg"):
            # Render lossless frames, then encode with a 64-colour palette: ~10x smaller than Pillow's GIF,
            # which wastes most of its bytes on dithering the starfield.
            with tempfile.TemporaryDirectory() as tmp:
                raw, pal = os.path.join(tmp, "raw.mkv"), os.path.join(tmp, "pal.png")
                anim.save(raw, writer="ffmpeg", fps=FPS, dpi=args.dpi, progress_callback=progress,
                          extra_args=["-vcodec", "ffv1"])
                ff = ["ffmpeg", "-loglevel", "error", "-y", "-i", raw]
                subprocess.run(ff + ["-vf", "palettegen=max_colors=64:stats_mode=diff", pal], check=True)
                subprocess.run(ff + ["-i", pal, "-lavfi", "paletteuse=dither=none:diff_mode=rectangle", SAVE_AS],
                               check=True)
        else:
            anim.save(SAVE_AS, writer="pillow", fps=FPS, dpi=args.dpi, progress_callback=progress)
    else:
        anim.save(SAVE_AS, writer="ffmpeg", fps=FPS, dpi=args.dpi, progress_callback=progress,
                  extra_args=["-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "23"])
    print(f"\nsaved {SAVE_AS}")
else:
    plt.show()
