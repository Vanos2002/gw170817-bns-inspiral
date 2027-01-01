"""
The last orbits on curved spacetime, with the magnetic fields and spins of both stars.

Same scene as gw170817_spacetime.py (which must be in the same folder): warped sheet, gravitational waves and
tidally stretched stars. Added here, from the spins and magnetic axes in the output of gw170817_magnetic.cpp:

  * white arrows   : spin axes
  * magenta arrows : magnetic axes (north pole), tilted from the spin axes by 30 and 60 degrees and carried around
                     by the rotation of each star
  * coloured loops : dipole field lines r = L sin^2(theta) of each star, co-rotating with it.
                     Each star's own dipole is drawn; the two fields are not added together, and the lines are not
                     bent by the companion or by the curvature of spacetime.

Parts of arrows and lines behind a star are hidden; parts below the sheet are drawn faintly.
Arrow lengths and the number of lines show directions only, not strengths.

Usage:  python gw170817_spacetime_magnetic.py [gw170817_orbit.csv]                 # interactive window (drag to rotate)
        python gw170817_spacetime_magnetic.py --save media/gw170817_spacetime_magnetic.mp4      # video (needs ffmpeg)
        All options of gw170817_spacetime.py work here too (--orbits, --seconds, ...).
"""
import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
import gw170817_spacetime as st

FIELD_SHELLS = (1.5, 2.2, 3.0)      # field line apex distances in units of the stellar radius
N_AZIMUTH = 6                       # field lines per shell
ARROW = 2.7                         # arrow length in units of the stellar radius
BELOW = 0.22                        # opacity of whatever lies below the sheet

S_AXIS = (st.data[:, 14:17], st.data[:, 17:20])
M_AXIS = (st.data[:, 20:23], st.data[:, 23:26])
SPIN_COLOR, MAG_COLOR, LINE_COLORS = "#ffffff", "#ff4df0", ("#ffd24d", "#5cf2d6")


def unit_at(time, axis):
    v = np.array([st.at(time, axis[:, i]) for i in range(3)])
    return v / np.linalg.norm(v)


def field_lines(R, n_pts=49):
    """Dipole field lines with the magnetic axis along z: (lines, points, 3)."""
    lines = []
    for L in np.array(FIELD_SHELLS) * R:
        th0 = np.arcsin(np.sqrt(R / L))
        th = np.linspace(th0, np.pi - th0, n_pts)
        rr = L * np.sin(th) ** 2
        for a in np.linspace(0, 2 * np.pi, N_AZIMUTH, endpoint=False):
            lines.append(np.column_stack((rr * np.sin(th) * np.cos(a), rr * np.sin(th) * np.sin(a), rr * np.cos(th))))
    return np.array(lines)


TEMPLATES = (field_lines(st.R1), field_lines(st.R2))


def opacity(P, stars, time, p1, p2):
    """1 = visible, BELOW = under (or behind) the sheet, 0 = inside or behind a star. P: (..., 3)"""
    out = st.camera_axes()[2]
    ray = out * st.DISTANCE - P
    ray /= np.linalg.norm(ray, axis=-1, keepdims=True)
    hidden = np.zeros(P.shape[:-1], bool)
    for c, R, eps, n in stars:                                   # does the sight line cross the (stretched) star?
        n3 = np.array([n[0], n[1], 0.0])
        a, b = 0.99 * R * (1 + eps), 0.99 * R * (1 - eps / 2)    # semi-axes along / across the line of centres

        def to_sphere(v):
            along = (v @ n3)[..., None]
            return along * n3 / a + (v - along * n3) / b
        q, d = to_sphere(P - c), to_sphere(ray)
        qd, dd, qq = np.sum(q * d, -1), np.sum(d * d, -1), np.sum(q * q, -1) - 1
        disc = qd**2 - dd * qq
        hidden |= (disc > 0) & (-qd + np.sqrt(np.maximum(disc, 0)) > 0)
    s = np.array([0.0, 2, 4, 7, 11, 16, 24])                     # is the sheet in between?
    Q = P[..., None, :] + s[:, None] * ray[..., None, :]
    sheet = st.sheet_height(Q[..., 0], Q[..., 1], time, p1, p2)[0]
    below = np.any(Q[..., 2] < sheet, axis=-1)
    return np.where(hidden, 0.0, np.where(below, BELOW, 1.0))


def add_lines(P, color, width, alpha, scene, zorder):
    """Draw polylines P (lines, points, 3), each short segment with its own opacity."""
    op = opacity((P[:, 1:] + P[:, :-1]) / 2, *scene)
    x, y = st.project(P[..., 0], P[..., 1], P[..., 2])
    xy = np.stack((x, y), axis=-1)
    seg = np.stack((xy[:, :-1], xy[:, 1:]), axis=2).reshape(-1, 2, 2)
    rgba = np.column_stack((np.tile(to_rgb(color), (len(seg), 1)), alpha * op.ravel()))
    keep = rgba[:, 3] > 0
    st.artists.append(st.ax.add_collection(
        LineCollection(seg[keep], colors=rgba[keep], linewidths=width, zorder=zorder), autolim=False))


def add_arrow(centre, axis, R, color, scene):
    tip, neck = ARROW * R, (ARROW - 0.55) * R
    shaft = centre + np.linspace(0, neck, 30)[:, None] * axis
    add_lines(shaft[None], color, 3.2, 1, scene, zorder=12)
    e1 = np.cross(axis, [1.0, 0, 0] if abs(axis[0]) < 0.8 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    a = np.linspace(0, 2 * np.pi, 17)[:, None]
    ring = centre + neck * axis + 0.2 * R * (np.cos(a) * e1 + np.sin(a) * e2)
    tri = np.stack((np.broadcast_to(centre + tip * axis, ring[1:].shape), ring[:-1], ring[1:]), axis=1)
    xy = np.stack(st.project(tri[..., 0], tri[..., 1], tri[..., 2]), axis=-1)
    op = opacity(tri.mean(axis=1), *scene)
    shade = np.array(to_rgb(color))
    rgba = np.column_stack((np.tile(shade, (16, 1)), op))
    st.artists.append(st.ax.add_collection(PolyCollection(xy, facecolors=rgba, edgecolors="none", zorder=13),
                                           autolim=False))


st.title.set_text("GW170817-like binary: magnetic fields and spins on curved spacetime")
st.ax.set_xlim(-31.5, 31.5); st.ax.set_ylim(-22, 20)               # closer view
st.fig.legend(handles=[Line2D([], [], color=SPIN_COLOR, lw=2.6, label="spin axis"),
                       Line2D([], [], color=MAG_COLOR, lw=2.6, label="magnetic axis (north)"),
                       Line2D([], [], color=LINE_COLORS[0], lw=1.4, label="field lines, star 1"),
                       Line2D([], [], color=LINE_COLORS[1], lw=1.4, label="field lines, star 2")],
              loc="upper right", bbox_to_anchor=(0.985, 0.93), fontsize=9, facecolor="black", framealpha=0.55,
              edgecolor="0.3")
FIELD_TEXT = f"surface field    {st.par['B1_gauss']:.0e} / {st.par['B2_gauss']:.0e} G\n"


def drawframe(k):
    before = st.drawn.get("scene")
    st.drawframe(k)
    if st.drawn["scene"] == before:                              # final hold, nothing changed
        return st.artists
    time = st.t_f[min(k, st.n_move - 1)]
    flat = np.array([1, 1, 0])                                   # stars are drawn in the plane z = 0
    p1, p2 = (np.array([st.at(time, X[:, i]) for i in range(3)]) for X in (st.X1, st.X2))
    s = np.hypot(*(p1 - p2)[:2])
    n = (p1 - p2)[:2] / s
    stars = [(p1 * flat, st.R1, st.tidal_eps(st.m1, st.m2, st.R1, st.par["Lambda1"], s), n),
             (p2 * flat, st.R2, st.tidal_eps(st.m2, st.m1, st.R2, st.par["Lambda2"], s), n)]
    scene = (stars, time, p1, p2)
    for (c, R, _, _), S, MH, tmpl, color in zip(stars, S_AXIS, M_AXIS, TEMPLATES, LINE_COLORS):
        spin, mag = unit_at(time, S), unit_at(time, MH)
        e1 = np.cross(spin, mag)                                 # locked to the spin axis: the pattern co-rotates
        e1 /= np.linalg.norm(e1)
        frame = np.column_stack((e1, np.cross(mag, e1), mag))
        add_lines(tmpl @ frame.T + c, color, 1.5, 0.9, scene, zorder=10)
        add_arrow(c, spin, R, SPIN_COLOR, scene)
        add_arrow(c, mag, R, MAG_COLOR, scene)
    st.info.set_text(FIELD_TEXT + st.info.get_text())
    return st.artists


if __name__ == "__main__":
    st.run(drawframe)
