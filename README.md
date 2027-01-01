# GW170817-like binary neutron star inspiral

Simulation and 3D animation of a GW170817-like binary neutron star inspiral, together with the earlier binary black hole (BBH) post-Newtonian animations.

[![GW170817 inspiral: final 10 orbits](media/gw170817_preview.gif)](media/gw170817.mp4)

*The final 10 orbits before contact. Click for the full inspiral video ([media/gw170817.mp4](media/gw170817.mp4)).*

## The last orbits in slow motion

[![The last orbits on curved spacetime](media/gw170817_spacetime_preview.gif)](media/gw170817_spacetime.mp4)

*Preview; click for the full video of the final 8 orbits ([media/gw170817_spacetime.mp4](media/gw170817_spacetime.mp4)).* The sheet shows the gravitational potential of the two stars, a visual aid rather than an exact embedding of the metric, with the outgoing gravitational waves enlarged 10 times. The tidal stretching of the stars is the leading-order estimate, drawn to scale. The simulation ends at contact, so the merged remnant is not shown.

### With magnetic fields and spins

[![Magnetic fields and spins on curved spacetime](media/gw170817_spacetime_magnetic_preview.gif)](media/gw170817_spacetime_magnetic.mp4)

*Preview; click for the full video ([media/gw170817_spacetime_magnetic.mp4](media/gw170817_spacetime_magnetic.mp4)).* White arrows are the spin axes, magenta arrows the magnetic axes (north), and the loops are the dipole field lines turning with each star. Each star's own dipole is drawn; the two fields are not combined. Arrow lengths and line density do not indicate strength.

## Gravitational-wave signal

The strain h₊, h× seen by an observer at D = 40 Mpc and inclination ι = 151° (the values for GW170817). It is computed with the quadrupole formula on the simulated orbit, from f_GW ≈ 145 Hz until the stars touch at ≈ 1.6 kHz: 0.85 s and about 189 GW cycles.

![GW170817-like waveform, h_plus and h_cross](media/gw170817_waveform.png)

The last 100 ms, compared with the same binary without tides (Λ₁ = Λ₂ = 0). With both signals lined up at contact, tidal attraction makes the real stars plunge slightly faster, so the two drift out of phase: over the final 0.1 s the tidal signal has 45.8 GW cycles against 46.1 without tides, a lag of about a third of a cycle.

![Last 100 ms: h_plus with and without tides](media/gw170817_waveform_zoom.png)

## Equations

All the equations in `gw170817_magnetic.cpp`, with explanations: [docs/gw170817_magnetic_equations.pdf](docs/gw170817_magnetic_equations.pdf) ([LaTeX source](docs/gw170817_magnetic_equations.tex)).

## Files

| File | Contents |
|---|---|
| `gw170817_magnetic.cpp` | BNS simulation: 3PN effective-one-body dynamics with resummed tides (Bini–Damour–Faye), 3.5PN + 1PN-tidal GW flux, leading spin–orbit coupling, and magnetic dipole–dipole forces and torques. The harmonic-gauge 3.5PN equations of motion are kept as an option (`USE_EOB = false`). The references and checks are in the file header. |
| `gw170817_plotting.py` | 3D animation: trajectories, spin and magnetic axes, and co-rotating dipole field lines. |
| `gw170817_spacetime.py` | Slow-motion animation of the last orbits: warped spacetime sheet, gravitational waves and tidally stretched stars. |
| `gw170817_spacetime_magnetic.py` | The same spacetime scene with the spin axes, magnetic axes and co-rotating dipole field lines of both stars (uses `gw170817_spacetime.py`). |
| `gw170817_gw_generating.py` | Waveform h₊, h× from the simulated orbit (quadrupole formula), with an optional comparison run. |
| `3_5PN_animation.cpp`, `cpp_plotting_interface.py` | BBH 3.5PN simulation (C++) and its plotter. |
| `3_5PN_animation.py`, `2PN_animation.py`, `3_5PN_gw_generating.py` | Python BBH simulations and GW generation. |

## Usage

```bash
g++ -O3 -std=c++17 -o gw170817_magnetic gw170817_magnetic.cpp
./gw170817_magnetic [B_surface_gauss] [output.csv] [tidal_scale]   # defaults: 1e12 gw170817_orbit.csv 1
python gw170817_plotting.py [gw170817_orbit.csv]
```

To save the animation instead of opening a window:

```bash
python gw170817_plotting.py --save media/gw170817.mp4            # full inspiral video (needs ffmpeg)
python gw170817_plotting.py --save media/gw170817_preview.gif \
       --frames 320 --fps 20 --dpi 60 --last-orbits 10           # short GIF of the final orbits
```

To make the slow-motion spacetime video (`--orbits` and `--seconds` set how much is shown and how slowly):

```bash
python gw170817_spacetime.py --save media/gw170817_spacetime.mp4  # omit --save to open a window
python gw170817_spacetime_magnetic.py --save media/gw170817_spacetime_magnetic.mp4  # with magnetic fields and spins
```

To make the waveform plots:

```bash
./gw170817_magnetic 1e12 pp.csv 0                                 # point-particle run (no tides) for comparison
python gw170817_gw_generating.py gw170817_orbit.csv pp.csv \
       --compare-label "(no tides)" --save-plots media            # omit --save-plots to open windows
```

- `B_surface_gauss`: surface magnetic field of both stars. The default is 1e12 G; try 1e17 to see a measurable magnetic effect.
- `tidal_scale`: multiplies both tidal deformabilities (Λ₁ = 150, Λ₂ = 340). Set it to 0 for point particles.
