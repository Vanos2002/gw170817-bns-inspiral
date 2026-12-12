# GW170817-like binary neutron star inspiral

Simulation and 3D animation of a GW170817-like binary neutron star inspiral, together with the earlier binary black hole (BBH) post-Newtonian animations.

## Files

| File | Contents |
|---|---|
| `gw170817_magnetic.cpp` | BNS simulation: 3PN effective-one-body dynamics with resummed tides (Bini–Damour–Faye), 3.5PN + 1PN-tidal GW flux, leading spin–orbit coupling, and magnetic dipole–dipole forces and torques. The harmonic-gauge 3.5PN equations of motion are kept as an option (`USE_EOB = false`). The references and checks are in the file header. |
| `gw170817_plotting.py` | 3D animation: trajectories, spin and magnetic axes, and co-rotating dipole field lines. |
| `3_5PN_animation.cpp`, `cpp_plotting_interface.py` | BBH 3.5PN simulation (C++) and its plotter. |
| `3_5PN_animation.py`, `2PN_animation.py`, `3_5PN_gw_generating.py` | Python BBH simulations and GW generation. |

## Usage

```bash
g++ -O3 -std=c++17 -o gw170817_magnetic gw170817_magnetic.cpp
./gw170817_magnetic [B_surface_gauss] [output.csv] [tidal_scale]   # defaults: 1e12 gw170817_orbit.csv 1
python gw170817_plotting.py [gw170817_orbit.csv]
```

- `B_surface_gauss`: surface magnetic field of both stars. The default is 1e12 G; try 1e17 to see a measurable magnetic effect.
- `tidal_scale`: multiplies both tidal deformabilities (Λ₁ = 150, Λ₂ = 340). Set it to 0 for point particles.
