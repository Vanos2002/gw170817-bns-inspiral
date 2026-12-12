// GW170817-like binary neutron star inspiral (EOB-resummed tides + 3.5PN flux + magnetic dipoles)
//
//   DYNAMICS (switch USE_EOB below)
//   USE_EOB = true (default): effective-one-body Hamiltonian (Buonanno & Damour 1999; Damour, Jaranowski & Schaefer 2000)
//       H = M sqrt(1 + 2 nu (H_eff/mu - 1)),  H_eff/mu = sqrt( A(u) [1 + p^2 + (A/D - 1) p_r^2 + 2 nu (4 - 3 nu) u^2 p_r^4] )
//       A(u) = 1 - 2u + 2 nu u^3 + (94/3 - 41 pi^2/32) nu u^4  + A_tidal(u)          (3PN, Taylor form)
//       D(u) = 1 - 6 nu u^2 + 2 (3 nu - 26) nu u^3
//       A_tidal = - sum_A kappa_A u^6 (1 + alpha1_A u + alpha2_A u^2)      (Bini, Damour & Faye, PRD 85, 124034 (2012))
//           kappa_A = 2 k2_A (m_B/m_A)(R_A/M)^5 = 3 X_B X_A^4 Lambda_A,  alpha1_A = (5/2) X_A,
//           alpha2_A = (337/28) X_A^2 + X_A/8 + 3  (2PN; = 85/14 for equal masses)
//       Checked numerically: the circular-orbit binding energy reproduces Blanchet's 3PN E(x) and the 1PN tidal E(x)
//       of Vines et al. The tides are "resummed": they enter through the u^6 pole-free potential A(u) instead of a
//       PN-expanded force, which is how state-of-the-art BNS waveform models (TEOBResumS, SEOBNR_T) treat them.
//       Spin-orbit: leading-order H_SO = (1/r^3) L.(2 S + 3/2 S*), which also gives the spin precession.
//       Radiation reaction: F = -(Flux / (Omega |J|)) p  with the 3.5PN (tails) + 1PN tidal flux below.
//       Positions are EOB coordinates (x1 = X2 r, x2 = -X1 r), used for the animation.
//   USE_EOB = false: harmonic-gauge PN equations of motion described below (kept for comparison).
//
//   point-particle orbit : complete harmonic-gauge equations of motion through 3.5PN
//                          1PN, 2PN, 3PN (conservative) + 2.5PN, 3.5PN (radiation reaction)
//                          Blanchet, Living Rev. Relativ. (2024 update of LRR 17, 2), Eqs. (357)-(359), with the
//                          3PN coefficients in "modified harmonic" coordinates, Eq. (362) (no gauge logarithms)
//   spin-orbit           : 1.5PN conservative + 3.5PN spin-orbit radiation reaction (Will 2005), as in 3_5PN_animation.cpp
//   tides                : adiabatic quadrupolar tides through 1PN, both stars deformable
//                          Vines, Flanagan & Hinderer, PRD 83, 084051 (2011), Eqs. (2.5)-(2.6)
//                          NOTE: the paper prints zeta_2 = +24(1 - 6 chi + chi^2). Energy conservation of its own
//                          Eq. (2.7) and the test-body limit (geodesic in Schwarzschild) both require
//                          zeta_2 = 8 xi_2 = -24(1 - 6 chi + chi^2), which is used here.
//                          Tidal radiation reaction: the point-particle RR is multiplied by
//                          f = 1 + sum_A lambda_A x^5 [k5(chi_A) + k6(chi_A) x],  x = (M omega)^(2/3),
//                          derived (symbolically) so that the quasi-circular GW flux equals the 1PN tidal flux of
//                          Vines et al., Eq. (3.7). At leading order this is the Flanagan-Hinderer flux.
//   radiation reaction   : two options (switch RR_FLUX_BALANCED below)
//     true  (default)    flux-balanced: tangential force normalised so that on quasi-circular orbits the conserved
//                        energy decreases at exactly the gauge-invariant GW flux F(x):
//                          point particles: 3.5PN flux including tails (Blanchet LRR Eq. (477)/(4.5PN flux), to x^{7/2})
//                          tides          : 1PN tidal flux (Vines et al. Eq. (3.7))
//                        a_RR = - F(x) / (2 mu v^2 dE/dv^2) v,  with E the harmonic 3PN conserved energy
//                        (constructed symbolically from the equations of motion; reproduces Blanchet's 3PN E(x))
//     false              the harmonic 2.5PN + 3.5PN point-particle RR terms of the equations of motion (x tidal factor).
//                        They contain no tails (those start at 4PN in the EOM) and their effective flux, truncated at
//                        1PN, is ~40% too small near merger; below r ~ 7-9 M the 3.5PN term outweighs the 2.5PN term
//                        and the orbit stops shrinking before contact. Kept for comparison.
//   magnetic field       : Newtonian dipole-dipole force and torques; dipoles co-rotate with the stars
//
// Units: geometrized Gaussian units (G = c = 1), lengths in units of G M_total / c^2.
//   Magnetic field has dimension 1/length:  B_geom [1/cm] = B [G] * sqrt(G) / c^2,  mu = B_p R^3 / 2.
//
// Usage:  ./gw170817_magnetic [B_surface_gauss] [output.csv] [tidal_scale]
//   e.g.  ./gw170817_magnetic 1e12                 (realistic pulsar field: no visible effect on the orbit)
//         ./gw170817_magnetic 1e17 magnetar.csv     (extreme magnetar field: effect becomes measurable)
//         ./gw170817_magnetic 1e12 pp.csv 0         (tides switched off: point particles, for comparison)
//   tidal_scale multiplies both Lambda_1 and Lambda_2 (1 = GW170817 values below)

#include <iostream>
#include <fstream>
#include <iomanip>
#include <array>
#include <cmath>
#include <string>
#include <cstdlib>
#include <algorithm>
using namespace std;

using Vec3 = array<double, 3>;

// ---------------------------------------------------------------------------------------------
// Physical constants (CGS) - Gaussian units are the natural choice for magnetic fields
// ---------------------------------------------------------------------------------------------
const double G_cgs  = 6.6743e-8;        // cm^3 g^-1 s^-2
const double c_cgs  = 2.99792458e10;    // cm/s
const double Msun_g = 1.98847e33;       // g

// ---------------------------------------------------------------------------------------------
// GW170817 parameters
//   masses : LVC, PRX 9, 011001 (2019), low-spin prior: m1 = 1.46, m2 = 1.27 Msun
//   radii  : LVC, PRL 121, 161101 (2018): R = 11.9 +- 1.4 km
//   spins  : low-spin prior |chi| < 0.05
//   tides  : LVC PRL 121, 161101 (2018): Lambda(1.4 Msun) = 190 (+390 -120) (common EOS);
//            scaled to the component masses with Lambda ~ m^-6  ->  Lambda_tilde ~ 250
//            (PRX 9, 011001: Lambda_tilde = 300 +420 -230)
//   B      : NOT measured. Old NS: 1e8 - 1e12 G, magnetars: 1e14 - 1e15 G
// ---------------------------------------------------------------------------------------------
const double m1_solar = 1.46;
const double m2_solar = 1.27;
const double M_total_solar = m1_solar + m2_solar;

const double R1_km = 11.9;
const double R2_km = 11.9;

const double Lambda1_0 = 150.0;             // dimensionless tidal deformability of NS 1 (1.46 Msun)
const double Lambda2_0 = 340.0;             // dimensionless tidal deformability of NS 2 (1.27 Msun)
double tidal_scale = 1.0;                   // overridable from command line (0 = no tides)

const double chi1 = 0.02;
const double chi2 = 0.02;
const Vec3 spin_dir1 = {0.3, 0.0, 1.0};     // normalised in main()
const Vec3 spin_dir2 = {-0.2, 0.3, 1.0};

double B1_gauss = 1e12;                     // polar surface field (overridable from command line)
double B2_gauss = 1e12;
const double alpha1_deg = 30.0;             // obliquity: angle between magnetic axis and spin axis
const double alpha2_deg = 60.0;
const double k_inertia = 0.35;              // I = k m R^2 (Lattimer & Schutz 2005: k ~ 0.35 for 1.4 Msun, 12 km)

// ---------------------------------------------------------------------------------------------
// Code units
// ---------------------------------------------------------------------------------------------
const double L0_cm  = G_cgs * M_total_solar * Msun_g / (c_cgs * c_cgs);   // 1 code length [cm]
const double T0_s   = L0_cm / c_cgs;                                       // 1 code time   [s]
const double B_to_code = sqrt(G_cgs) / (c_cgs * c_cgs) * L0_cm;           // Gauss -> code units

const double m1 = m1_solar / M_total_solar;
const double m2 = m2_solar / M_total_solar;
const double M  = m1 + m2;                  // = 1
const double mu = m1 * m2 / M;              // reduced mass
const double nu = mu / M;                   // symmetric mass ratio

const double R1 = R1_km * 1e5 / L0_cm;      // stellar radii in code units
const double R2 = R2_km * 1e5 / L0_cm;
const double I1 = k_inertia * m1 * R1 * R1; // moments of inertia
const double I2 = k_inertia * m2 * R2 * R2;

double Lambda1 = 0.0, Lambda2 = 0.0;        // dimensionless tidal deformabilities, set in main()
double lambda1 = 0.0;                       // tidal deformabilities lambda = Lambda m^5 (code units), set in main()
double lambda2 = 0.0;

double mu1_mag = 0.0;                       // magnetic dipole moments (code units), set in main()
double mu2_mag = 0.0;

const double rsc = 30.0 * M;                // initial separation
const bool RR_FLUX_BALANCED = true;         // see header (harmonic-PN mode only)
const bool USE_EOB = true;                  // EOB dynamics with resummed tides (default) vs harmonic PN equations of motion
const bool EOB_TIDAL_2PN = true;            // include the 2PN tidal coefficient alpha2 in A_tidal

// ---------------------------------------------------------------------------------------------
// Vector / state algebra
// ---------------------------------------------------------------------------------------------
template <size_t K> array<double, K> operator+(const array<double, K>& a, const array<double, K>& b) {
    array<double, K> r; for (size_t i = 0; i < K; ++i) r[i] = a[i] + b[i]; return r;
}
template <size_t K> array<double, K> operator-(const array<double, K>& a, const array<double, K>& b) {
    array<double, K> r; for (size_t i = 0; i < K; ++i) r[i] = a[i] - b[i]; return r;
}
template <size_t K> array<double, K> operator*(const array<double, K>& a, double s) {
    array<double, K> r; for (size_t i = 0; i < K; ++i) r[i] = a[i] * s; return r;
}
template <size_t K> array<double, K> operator*(double s, const array<double, K>& a) { return a * s; }
template <size_t K> array<double, K> operator/(const array<double, K>& a, double s) { return a * (1.0 / s); }
template <size_t K> double dot(const array<double, K>& a, const array<double, K>& b) {
    double s = 0.0; for (size_t i = 0; i < K; ++i) s += a[i] * b[i]; return s;
}
template <size_t K> double norm(const array<double, K>& a) { return sqrt(dot(a, a)); }
Vec3 cross(const Vec3& a, const Vec3& b) {
    return {a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]};
}
Vec3 normalized(const Vec3& a) { return a / norm(a); }

// State: positions, velocities, spins and unit magnetic axes of both stars
constexpr int NSTATE = 24;
using State = array<double, NSTATE>;
enum Index { X1 = 0, V1 = 3, X2 = 6, V2 = 9, S1 = 12, S2 = 15, MH1 = 18, MH2 = 21 };

Vec3 get3(const State& s, int i) { return {s[i], s[i + 1], s[i + 2]}; }
void set3(State& s, int i, const Vec3& v) { s[i] = v[0]; s[i + 1] = v[1]; s[i + 2] = v[2]; }

// ---------------------------------------------------------------------------------------------
// Point-particle accelerations (relative, CM frame, harmonic gauge):  a = -(M/r^2) [(1 + A) n + B v]
//   Blanchet LRR, Eqs. (357)-(359); 3PN part in modified harmonic coordinates, Eq. (362).
//   u = M/r, v2 = v^2, rd = n.v
// ---------------------------------------------------------------------------------------------
Vec3 acceleration_N(double r, const Vec3& n) { return n * (-M / (r * r)); }

// 1PN + 2PN + 3PN conservative part
Vec3 acceleration_pp_conservative(double r, const Vec3& n, const Vec3& v, double v2, double rd) {
    const double u = M / r, u2 = u * u, u3 = u2 * u;
    const double n2 = nu * nu, n3 = n2 * nu, pi2 = M_PI * M_PI;
    const double rd2 = rd * rd, rd3 = rd2 * rd, rd4 = rd2 * rd2, rd5 = rd4 * rd, rd6 = rd4 * rd2;
    const double v4 = v2 * v2, v6 = v4 * v2;

    double A1 = -1.5 * rd2 * nu + v2 + 3.0 * nu * v2 - u * (4.0 + 2.0 * nu);
    double B1 = -4.0 * rd + 2.0 * rd * nu;

    double A2 = 15.0 / 8.0 * rd4 * nu - 45.0 / 8.0 * rd4 * n2 - 4.5 * rd2 * nu * v2 + 6.0 * rd2 * n2 * v2
              + 3.0 * nu * v4 - 4.0 * n2 * v4
              + u * (-2.0 * rd2 - 25.0 * rd2 * nu - 2.0 * rd2 * n2 - 6.5 * nu * v2 + 2.0 * n2 * v2)
              + u2 * (9.0 + 87.0 / 4.0 * nu);
    double B2 = 4.5 * rd3 * nu + 3.0 * rd3 * n2 - 7.5 * rd * nu * v2 - 2.0 * rd * n2 * v2
              + u * (2.0 * rd + 20.5 * rd * nu + 4.0 * rd * n2);

    double A3 = -35.0 / 16.0 * rd6 * nu + 175.0 / 16.0 * rd6 * n2 - 175.0 / 16.0 * rd6 * n3
              + 7.5 * rd4 * nu * v2 - 135.0 / 4.0 * rd4 * n2 * v2 + 255.0 / 8.0 * rd4 * n3 * v2
              - 7.5 * rd2 * nu * v4 + 237.0 / 8.0 * rd2 * n2 * v4 - 22.5 * rd2 * n3 * v4
              + 11.0 / 4.0 * nu * v6 - 49.0 / 4.0 * n2 * v6 + 13.0 * n3 * v6
              + u * (79.0 * rd4 * nu - 34.5 * rd4 * n2 - 30.0 * rd4 * n3
                     - 121.0 * rd2 * nu * v2 + 16.0 * rd2 * n2 * v2 + 20.0 * rd2 * n3 * v2
                     + 75.0 / 4.0 * nu * v4 + 8.0 * n2 * v4 - 10.0 * n3 * v4)
              + u2 * (rd2 + 22717.0 / 168.0 * rd2 * nu + 11.0 / 8.0 * rd2 * n2 - 7.0 * rd2 * n3
                      + 615.0 / 64.0 * rd2 * nu * pi2 - 20827.0 / 840.0 * nu * v2 + n3 * v2
                      - 123.0 / 64.0 * nu * pi2 * v2)
              + u3 * (-16.0 - 1399.0 / 12.0 * nu - 35.5 * n2 + 41.0 / 16.0 * nu * pi2);
    double B3 = -45.0 / 8.0 * rd5 * nu + 15.0 * rd5 * n2 + 15.0 / 4.0 * rd5 * n3
              + 12.0 * rd3 * nu * v2 - 111.0 / 4.0 * rd3 * n2 * v2 - 12.0 * rd3 * n3 * v2
              - 65.0 / 8.0 * rd * nu * v4 + 19.0 * rd * n2 * v4 + 6.0 * rd * n3 * v4
              + u * (329.0 / 6.0 * rd3 * nu + 29.5 * rd3 * n2 + 18.0 * rd3 * n3
                     - 15.0 * rd * nu * v2 - 27.0 * rd * n2 * v2 - 10.0 * rd * n3 * v2)
              + u2 * (-4.0 * rd - 5849.0 / 840.0 * rd * nu + 25.0 * rd * n2 + 8.0 * rd * n3
                      - 123.0 / 32.0 * rd * nu * pi2);

    return (n * (A1 + A2 + A3) + v * (B1 + B2 + B3)) * (-M / (r * r));
}

// 2.5PN + 3.5PN radiation reaction
Vec3 acceleration_pp_RR(double r, const Vec3& n, const Vec3& v, double v2, double rd) {
    const double u = M / r, u2 = u * u;
    const double rd2 = rd * rd, rd4 = rd2 * rd2, v4 = v2 * v2;

    double A25 = 1.6 * u * nu * rd * (-17.0 / 3.0 * u - 3.0 * v2);
    double B25 = 1.6 * u * nu * (3.0 * u + v2);
    double A35 = u * nu * rd * (u2 * (3956.0 / 35.0 + 184.0 / 5.0 * nu) + u * v2 * (692.0 / 35.0 - 724.0 / 15.0 * nu)
                                + v4 * (366.0 / 35.0 + 12.0 * nu) + u * rd2 * (294.0 / 5.0 + 376.0 / 5.0 * nu)
                                - v2 * rd2 * (114.0 + 12.0 * nu) + 112.0 * rd4);
    double B35 = u * nu * (u2 * (-1060.0 / 21.0 - 104.0 / 5.0 * nu) + u * v2 * (164.0 / 21.0 + 148.0 / 5.0 * nu)
                           + v4 * (-626.0 / 35.0 - 12.0 / 5.0 * nu) + u * rd2 * (-82.0 / 3.0 - 848.0 / 15.0 * nu)
                           + v2 * rd2 * (678.0 / 5.0 + 12.0 / 5.0 * nu) - 120.0 * rd4);

    return (n * (A25 + A35) + v * (B25 + B35)) * (-M / (r * r));
}

Vec3 acceleration_SO(const Vec3& Sp, const Vec3& L, double r, const Vec3& n, double vr, const Vec3& v, const Vec3& xi) {
    Vec3 s = Sp * 4.0 + xi * 3.0;
    Vec3 sum = n * (1.5 / r * dot(L, s)) - cross(v, s) + cross(n, s) * (1.5 * vr);
    return sum / (r * r * r);
}

Vec3 acceleration_2_5PN(double r, const Vec3& n, double vr, double v_abs, const Vec3& v) {
    double pref = 8.0 * nu * M * M / (5.0 * r * r * r);
    return (n * (vr * (3.0 * v_abs * v_abs + 17.0 * M / (3.0 * r))) - v * (v_abs * v_abs + 3.0 * M / r)) * pref;
}

// 3.5PN spin-orbit radiation reaction (Will 2005) - identical to 3_5PN_animation.cpp
Vec3 acceleration_3_5PN_SO(double vr, double r, double v_abs, const Vec3& L, const Vec3& n, const Vec3& v,
                           const Vec3& Sp, const Vec3& xi) {
    double v2 = v_abs * v_abs, v4 = v2 * v2, vr2 = vr * vr, vr4 = vr2 * vr2;
    double LS = dot(L, Sp), LX = dot(L, xi);

    Vec3 t_n  = n * (vr / r * ((120.0 * v2 + 280.0 * vr2 + 453.0 * M / r) * LS
                             + (285.0 * v2 - 245.0 * vr2 + 211.0 * M / r) * LX));
    Vec3 t_v  = v * (1.0 / r * ((87.0 * v2 - 675.0 * vr2 - 901.0 * M / (3.0 * r)) * LS
                              + 4.0 * (6.0 * v2 - 75.0 * vr2 - 41.0 * M / r) * LX));
    Vec3 t_vs = cross(v, Sp) * (-2.0 * vr / 3.0 * (48.0 * v2 + 15.0 * vr2 + 364.0 * M / r));
    Vec3 t_vx = cross(v, xi) * (-vr / 3.0 * (375.0 * v2 - 195.0 * vr2 + 640.0 * M / r));
    Vec3 t_ns = cross(n, Sp) * (0.5 * (31.0 * v4 - 260.0 * v2 * vr2 + 245.0 * vr4
                                       - 689.0 * v2 * M / (3.0 * r) + 537.0 * vr2 * M / r + 4.0 * M * M / (3.0 * r * r)));
    Vec3 t_nx = cross(n, xi) * (-0.5 * (29.0 * v4 - 40.0 * v2 * vr2 - 245.0 * vr4
                                        + 211.0 * v2 * M / r - 1019.0 * vr2 * M / r - 80.0 * M * M / (r * r)));

    return (t_n + t_v + t_vs + t_vx + t_ns + t_nx) * (-nu * M / (5.0 * r * r * r * r));
}

// ---------------------------------------------------------------------------------------------
// Adiabatic tides through 1PN (Vines, Flanagan & Hinderer 2011, Eqs. (2.5)-(2.6), zeta_2 corrected)
//   deformable star with mass fraction chi = m_A/M, other star chi_o = 1 - chi, deformability lambda_A:
//   Lam = (3/2) (chi_o/chi) lambda_A
//   a = -(M/r^2) 6 Lam/r^5 n + (M/r^2)(Lam/r^5) [ z1 v^2 n + z2 rd^2 n + z3 (M/r) n + z4 rd v ]
// ---------------------------------------------------------------------------------------------
Vec3 acceleration_tidal_one_star(double chi, double lambda_A, double r, const Vec3& n, const Vec3& v, double v2, double rd) {
    if (lambda_A == 0.0) return {0.0, 0.0, 0.0};
    double chi_o = 1.0 - chi;
    double Lam5 = 1.5 * chi_o / chi * lambda_A / pow(r, 5);
    double z1 = -3.0 * (2.0 - chi) * (1.0 + 6.0 * chi);
    double z2 = -24.0 * (1.0 - 6.0 * chi + chi * chi);
    double z3 = 66.0 + 9.0 * chi - 19.0 * chi * chi;
    double z4 = 6.0 * (2.0 - chi) * (3.0 - 2.0 * chi);
    double cn = -6.0 + z1 * v2 + z2 * rd * rd + z3 * M / r;
    return (n * cn + v * (z4 * rd)) * (M / (r * r) * Lam5);
}

Vec3 acceleration_tidal(double r, const Vec3& n, const Vec3& v, double v2, double rd) {
    return acceleration_tidal_one_star(m1 / M, lambda1, r, n, v, v2, rd)
         + acceleration_tidal_one_star(m2 / M, lambda2, r, n, v, v2, rd);
}

// Tidal enhancement of the point-particle radiation reaction, as a function of x = (M omega)^(2/3).
// Makes the quasi-circular GW flux equal to Vines et al. Eq. (3.7) through 1PN tidal order:
//   f = 1 + sum_A lambda_A x^5 [k5 + k6 x]
//   k5 = 3 (29 - 21 chi) / (4 chi)
//   k6 = -(20580 chi^3 - 25536 chi^2 + 10731 chi - 12935) / (448 chi)
double tidal_radiation_factor(double x) {
    auto term = [x](double chi, double lambda_A) {
        double k5 = 3.0 * (29.0 - 21.0 * chi) / (4.0 * chi);
        double k6 = -(20580.0 * chi * chi * chi - 25536.0 * chi * chi + 10731.0 * chi - 12935.0) / (448.0 * chi);
        return lambda_A / pow(M, 5) * pow(x, 5) * (k5 + k6 * x);
    };
    return 1.0 + term(m1 / M, lambda1) + term(m2 / M, lambda2);
}

// ---------------------------------------------------------------------------------------------
// Flux-balanced radiation reaction
// ---------------------------------------------------------------------------------------------
// dE/d(v^2) of the conserved energy per unit reduced mass at rdot = 0:
//   point particles: harmonic (MH) 3PN energy; tides: Vines et al. Eq. (2.7)
double energy_dv2(double u, double v2) {
    const double n = nu, n2 = n * n, n3 = n2 * n, pi2 = M_PI * M_PI;
    double G = 0.5 + v2 * (0.75 - 2.25 * n) + v2 * v2 * (15.0 / 16.0 - 105.0 / 16.0 * n + 195.0 / 16.0 * n2)
             + v2 * v2 * v2 * (35.0 / 32.0 - 413.0 / 32.0 * n + 833.0 / 16.0 * n2 - 2261.0 / 32.0 * n3)
             + u * (1.5 + 0.5 * n + v2 * (21.0 / 4.0 - 23.0 / 4.0 * n - 27.0 / 4.0 * n2)
                    + v2 * v2 * (165.0 / 16.0 - 645.0 / 16.0 * n + 87.0 / 4.0 * n2 + 975.0 / 16.0 * n3))
             + u * u * (7.0 / 4.0 - 55.0 / 8.0 * n + 0.5 * n2 + v2 * (135.0 / 8.0 - 97.0 / 4.0 * n + 203.0 / 4.0 * n2 - 13.5 * n3))
             + u * u * u * (5.0 / 4.0 - 6747.0 / 280.0 * n + 41.0 / 64.0 * pi2 * n - 21.0 / 4.0 * n2 + 0.5 * n3);
    auto tidal = [u](double chi, double lambda_A) {        // u v^2 xi_1 Lam / r^5 term of Eq. (2.7)
        double chi_o = 1.0 - chi;
        return 0.5 * chi_o * (5.0 + chi) * 1.5 * chi_o / chi * lambda_A / pow(M, 5) * pow(u, 6);
    };
    return G + tidal(m1 / M, lambda1) + tidal(m2 / M, lambda2);
}

// GW energy flux divided by the reduced mass, as a function of x = (M omega)^(2/3)
double gw_flux_over_mu(double x) {
    const double n = nu, n2 = n * n, n3 = n2 * n, pi = M_PI, gE = 0.5772156649015329;
    double pp = 1.0 + (-1247.0 / 336.0 - 35.0 / 12.0 * n) * x + 4.0 * pi * pow(x, 1.5)
              + (-44711.0 / 9072.0 + 9271.0 / 504.0 * n + 65.0 / 18.0 * n2) * x * x
              + (-8191.0 / 672.0 - 583.0 / 24.0 * n) * pi * pow(x, 2.5)
              + (6643739519.0 / 69854400.0 + 16.0 / 3.0 * pi * pi - 1712.0 / 105.0 * gE - 856.0 / 105.0 * log(16.0 * x)
                 + (-134543.0 / 7776.0 + 41.0 / 48.0 * pi * pi) * n - 94403.0 / 3024.0 * n2 - 775.0 / 324.0 * n3) * x * x * x
              + (-16285.0 / 504.0 + 214745.0 / 1728.0 * n + 193385.0 / 3024.0 * n2) * pi * pow(x, 3.5);
    auto tidal = [x](double chi, double lambda_A) {
        double lh = lambda_A / pow(M, 5) * pow(x, 5);
        return 6.0 * (3.0 - 2.0 * chi) / chi * lh
             + (-704.0 - 1803.0 * chi + 4501.0 * chi * chi - 2170.0 * chi * chi * chi) / (28.0 * chi) * x * lh;
    };
    return 32.0 / 5.0 * nu * pow(x, 5) * (pp + tidal(m1 / M, lambda1) + tidal(m2 / M, lambda2));
}

Vec3 acceleration_flux_balanced_RR(double r, const Vec3& v, double v2, double x) {
    return v * (-gw_flux_over_mu(x) / (2.0 * v2 * energy_dv2(M / r, v2)));
}

// Dimensionless combination that governs the GW phase (Favata 2014)
double Lambda_tilde(double L1, double L2) {
    return 16.0 / 13.0 * ((m1 + 12.0 * m2) * pow(m1, 4) * L1 + (m2 + 12.0 * m1) * pow(m2, 4) * L2) / pow(M, 5);
}

double tidal_to_newtonian_ratio(double r) {
    return 1.5 * (lambda1 * m2 * m2 + lambda2 * m1 * m1) / pow(r, 6) / (m1 * m2 / r);
}

// ---------------------------------------------------------------------------------------------
// Magnetic dipole-dipole interaction (Newtonian, Gaussian units)
//   U  = [ mu1.mu2 - 3 (mu1.n)(mu2.n) ] / r^3                  n = (x1 - x2)/r
//   F1 = 3/r^4 [ (mu1.n) mu2 + (mu2.n) mu1 + (mu1.mu2) n - 5 (mu1.n)(mu2.n) n ]   (force on star 1)
//   B_j(at i) = [ 3 n (mu_j.n) - mu_j ] / r^3,   torque on star i: tau_i = mu_i x B_j
// ---------------------------------------------------------------------------------------------
Vec3 dipole_force_on_1(const Vec3& mu1v, const Vec3& mu2v, const Vec3& n, double r) {
    double a = dot(mu1v, n), b = dot(mu2v, n), ab = dot(mu1v, mu2v);
    return (mu2v * a + mu1v * b + n * (ab - 5.0 * a * b)) * (3.0 / (r * r * r * r));
}

Vec3 dipole_field(const Vec3& muv, const Vec3& n, double r) {
    return (n * (3.0 * dot(muv, n)) - muv) / (r * r * r);
}

double dipole_energy(const Vec3& mu1v, const Vec3& mu2v, const Vec3& n, double r) {
    return (dot(mu1v, mu2v) - 3.0 * dot(mu1v, n) * dot(mu2v, n)) / (r * r * r);
}

// Angular velocity of the stellar crust (= of the magnetic axis):
//   rotation about the spin axis with Omega = |S|/I, plus the rotation that moves the spin axis itself,
//   omega_perp = s_hat x dS/dt / |S|  (precession from spin-orbit coupling and from the magnetic torque)
Vec3 body_angular_velocity(const Vec3& S, const Vec3& dSdt, double I) {
    double s = norm(S);
    if (s < 1e-30) return {0.0, 0.0, 0.0};
    Vec3 sh = S / s;
    return sh * (s / I) + cross(sh, dSdt) / s;
}

// ---------------------------------------------------------------------------------------------
// Effective-one-body dynamics (see header). Variables: relative EOB position x, momentum per unit reduced mass p.
// ---------------------------------------------------------------------------------------------
struct EOBPotentials { double A, dA, D, dD; };         // derivatives with respect to u = M/r

EOBPotentials eob_potentials(double u) {
    const double a4 = 94.0 / 3.0 - 41.0 / 32.0 * M_PI * M_PI;
    EOBPotentials P;
    P.A  = 1.0 - 2.0 * u + 2.0 * nu * u * u * u + a4 * nu * u * u * u * u;
    P.dA = -2.0 + 6.0 * nu * u * u + 4.0 * a4 * nu * u * u * u;
    auto tidal = [&P, u](double XA, double LambdaA) {
        if (LambdaA == 0.0) return;
        double XB = 1.0 - XA;
        double kappa = 3.0 * XB * pow(XA, 4) * LambdaA;
        double al1 = 2.5 * XA;
        double al2 = EOB_TIDAL_2PN ? 337.0 / 28.0 * XA * XA + XA / 8.0 + 3.0 : 0.0;
        double u5 = pow(u, 5), u6 = u5 * u;
        P.A  -= kappa * u6 * (1.0 + al1 * u + al2 * u * u);
        P.dA -= kappa * (6.0 * u5 + 7.0 * al1 * u6 + 8.0 * al2 * u6 * u);
    };
    tidal(m1 / M, Lambda1);
    tidal(m2 / M, Lambda2);
    P.D  = 1.0 - 6.0 * nu * u * u + 2.0 * (3.0 * nu - 26.0) * nu * u * u * u;
    P.dD = -12.0 * nu * u + 6.0 * (3.0 * nu - 26.0) * nu * u * u;
    return P;
}

// Conservative orbital Hamilton equations (no spin): returns xdot, pdot, H/M and H_eff/mu
void eob_orbital(const Vec3& x, const Vec3& p, Vec3& xdot, Vec3& pdot, double& H, double& Heff) {
    double r = norm(x), u = M / r;
    Vec3 n = x / r;
    double pr = dot(n, p), p2 = dot(p, p);
    EOBPotentials P = eob_potentials(u);
    double AD = P.A / P.D, dAD = (P.dA * P.D - P.A * P.dD) / (P.D * P.D);
    double z3 = 2.0 * nu * (4.0 - 3.0 * nu);
    double W = 1.0 + p2 + (AD - 1.0) * pr * pr + z3 * pr * pr * pr * pr * u * u;
    Heff = sqrt(P.A * W);
    H = sqrt(1.0 + 2.0 * nu * (Heff - 1.0));
    double pref = 1.0 / (2.0 * Heff * H);                     // dH/d(A W) per unit reduced mass
    double dW_dpr = 2.0 * (AD - 1.0) * pr + 4.0 * z3 * pr * pr * pr * u * u;
    double dW_du  = pr * pr * dAD + 2.0 * z3 * pr * pr * pr * pr * u;
    xdot = (p * 2.0 + n * dW_dpr) * (P.A * pref);
    Vec3 grad = n * (-u * u / M * (P.dA * W + P.A * dW_du)) + (p - n * pr) * (P.A * dW_dpr / r);
    pdot = grad * (-pref);
}

// Circular EOB orbit at separation r (no spin): angular momentum per unit reduced mass, j^2 = -A'/(u^2 A)'
double eob_circular_j(double r) {
    double u = M / r;
    EOBPotentials P = eob_potentials(u);
    return sqrt(-P.dA / (2.0 * u * P.A + u * u * P.dA));
}

State derivatives_eob(const State& y) {
    Vec3 x = get3(y, X1) - get3(y, X2), p = get3(y, V1) - get3(y, V2);
    Vec3 Sp1 = get3(y, S1), Sp2 = get3(y, S2);
    Vec3 mh1 = get3(y, MH1), mh2 = get3(y, MH2);
    double r = norm(x);
    Vec3 n = x / r;

    Vec3 xdot, pdot; double H, Heff;
    eob_orbital(x, p, xdot, pdot, H, Heff);

    // leading-order spin-orbit Hamiltonian  H_SO/mu = (1/r^3) (x cross p).S_eff,  S_eff = 2 S + 3/2 S*
    Vec3 Seff = (Sp1 + Sp2) * 2.0 + (Sp1 * (m2 / m1) + Sp2 * (m1 / m2)) * 1.5;
    Vec3 Lp = cross(x, p);
    double r3 = r * r * r;
    xdot = xdot + cross(Seff, x) / r3;
    pdot = pdot - cross(p, Seff) / r3 + n * (3.0 * dot(Lp, Seff) / (r3 * r));

    // radiation reaction: torque balance dJ/dt = -Flux/Omega, force along p
    double Omega = norm(cross(x, xdot)) / (r * r);
    double x_orb = pow(M * Omega, 2.0 / 3.0);
    pdot = pdot - p * (gw_flux_over_mu(x_orb) / (Omega * norm(Lp)));

    // magnetic dipole-dipole force (per unit reduced mass) and torques
    Vec3 mu1v = mh1 * mu1_mag, mu2v = mh2 * mu2_mag;
    pdot = pdot + dipole_force_on_1(mu1v, mu2v, n, r) / mu;
    Vec3 tau1 = cross(mu1v, dipole_field(mu2v, n, r));
    Vec3 tau2 = cross(mu2v, dipole_field(mu1v, n * -1.0, r));

    State d{};
    set3(d, X1, xdot * (m2 / M));
    set3(d, X2, xdot * (-m1 / M));
    set3(d, V1, pdot * (m2 / M));
    set3(d, V2, pdot * (-m1 / M));
    // spin precession from H_SO: dS_A/dt = (mu/r^3)(2 + 3/2 m_B/m_A) (x cross p) x S_A  (+ magnetic torque)
    Vec3 dS1 = cross(Lp, Sp1) * (mu / r3 * (2.0 + 1.5 * m2 / m1)) + tau1;
    Vec3 dS2 = cross(Lp, Sp2) * (mu / r3 * (2.0 + 1.5 * m1 / m2)) + tau2;
    set3(d, S1, dS1);
    set3(d, S2, dS2);
    set3(d, MH1, cross(body_angular_velocity(Sp1, dS1, I1), mh1));
    set3(d, MH2, cross(body_angular_velocity(Sp2, dS2, I2), mh2));
    return d;
}

// ---------------------------------------------------------------------------------------------
// Harmonic-gauge PN equations of motion
// ---------------------------------------------------------------------------------------------
State derivatives_harmonic(const State& y) {
    Vec3 x1 = get3(y, X1), v1 = get3(y, V1), x2 = get3(y, X2), v2 = get3(y, V2);
    Vec3 Sp1 = get3(y, S1), Sp2 = get3(y, S2);
    Vec3 mh1 = get3(y, MH1), mh2 = get3(y, MH2);

    Vec3 rvec = x1 - x2, vvec = v1 - v2;
    double r = norm(rvec);
    Vec3 n = rvec / r;
    double v_abs = norm(vvec);
    double vr = dot(n, vvec);

    Vec3 Sp = Sp1 + Sp2;
    Vec3 L = cross(rvec, vvec);
    Vec3 xi = Sp1 * (m2 / m1) + Sp2 * (m1 / m2);

    // Point-particle 3PN conservative + spin-orbit + 1PN tides
    double v2rel = v_abs * v_abs;
    Vec3 a = acceleration_N(r, n) + acceleration_pp_conservative(r, n, vvec, v2rel, vr)
           + acceleration_SO(Sp, L, r, n, vr, vvec, xi)
           + acceleration_tidal(r, n, vvec, v2rel, vr);

    // Radiation reaction (point particles + tides, see header) + 3.5PN spin-orbit RR
    double x_orb = pow(norm(L) / (r * r) * M, 2.0 / 3.0);      // x = (M omega)^(2/3)
    Vec3 a_RR = RR_FLUX_BALANCED ? acceleration_flux_balanced_RR(r, vvec, v2rel, x_orb)
                                 : acceleration_pp_RR(r, n, vvec, v2rel, vr) * tidal_radiation_factor(x_orb);
    a = a + a_RR + acceleration_3_5PN_SO(vr, r, v_abs, L, n, vvec, Sp, xi);

    // Magnetic dipole-dipole: relative acceleration = F1/m1 - F2/m2 = F1 / mu
    Vec3 mu1v = mh1 * mu1_mag, mu2v = mh2 * mu2_mag;
    Vec3 F1 = dipole_force_on_1(mu1v, mu2v, n, r);
    a = a + F1 / mu;

    State d{};
    set3(d, X1, v1);
    set3(d, X2, v2);
    set3(d, V1, a * (m2 / M));
    set3(d, V2, a * (-m1 / M));

    // Spins: spin-orbit precession (as in the BBH code) + magnetic torque
    double spin_fac1 = nu * M / (r * r * r) * (2.0 + 1.5 * m2 / m1);
    double spin_fac2 = nu * M / (r * r * r) * (2.0 + 1.5 * m1 / m2);
    Vec3 tau1 = cross(mu1v, dipole_field(mu2v, n, r));    // field of star 2 at star 1
    Vec3 tau2 = cross(mu2v, dipole_field(mu1v, n * -1.0, r));
    Vec3 dS1 = cross(L, Sp1) * spin_fac1 + tau1;
    Vec3 dS2 = cross(L, Sp2) * spin_fac2 + tau2;
    set3(d, S1, dS1);
    set3(d, S2, dS2);

    // Magnetic axes co-rotate with the stars
    set3(d, MH1, cross(body_angular_velocity(Sp1, dS1, I1), mh1));
    set3(d, MH2, cross(body_angular_velocity(Sp2, dS2, I2), mh2));
    return d;
}

State derivatives(const State& y) { return USE_EOB ? derivatives_eob(y) : derivatives_harmonic(y); }

// Body velocities (in EOB mode the state holds momenta; the coordinate velocity is xdot)
void body_velocities(const State& y, Vec3& v1, Vec3& v2) {
    if (!USE_EOB) { v1 = get3(y, V1); v2 = get3(y, V2); return; }
    State d = derivatives(y);
    v1 = get3(d, X1); v2 = get3(d, X2);
}

// ---------------------------------------------------------------------------------------------
// Integrator: RK4 with step doubling (as in the BBH code)
// ---------------------------------------------------------------------------------------------
void rk4_step(State& y, double dt) {
    State k1 = derivatives(y);
    State k2 = derivatives(y + k1 * (0.5 * dt));
    State k3 = derivatives(y + k2 * (0.5 * dt));
    State k4 = derivatives(y + k3 * dt);
    y = y + (k1 + k2 * 2.0 + k3 * 2.0 + k4) * (dt / 6.0);
}

bool rk4_adaptive_step(State& y, double& t, double& dt, double tol) {
    State y_full = y, y_half = y;
    rk4_step(y_full, dt);
    rk4_step(y_half, 0.5 * dt);
    rk4_step(y_half, 0.5 * dt);
    double err = norm(y_full - y_half);

    if (err < tol) {
        y = y_half;
        // keep magnetic axes exactly unit length
        set3(y, MH1, normalized(get3(y, MH1)));
        set3(y, MH2, normalized(get3(y, MH2)));
        t += dt;
        dt *= min(2.0, 0.9 * pow(tol / (err + 1e-16), 0.2));
        return true;
    }
    dt *= max(0.1, 0.9 * pow(tol / (err + 1e-16), 0.25));
    return false;
}

void write_row(ofstream& out, double t, double phi, const State& y) {
    State o = y;                                   // write coordinate velocities (not EOB momenta)
    Vec3 v1, v2; body_velocities(y, v1, v2);
    set3(o, V1, v1); set3(o, V2, v2);
    out << t << "," << phi;
    for (int i = 0; i < NSTATE; ++i) out << "," << o[i];
    out << "\n";
}

double magnetic_to_newtonian_ratio(const State& y) {
    Vec3 rvec = get3(y, X1) - get3(y, X2);
    double r = norm(rvec);
    double U = dipole_energy(get3(y, MH1) * mu1_mag, get3(y, MH2) * mu2_mag, rvec / r, r);
    return fabs(U) / (m1 * m2 / r);
}

// ---------------------------------------------------------------------------------------------
int main(int argc, char** argv) {
    if (argc > 1) { B1_gauss = B2_gauss = atof(argv[1]); }
    string outname = (argc > 2) ? argv[2] : "gw170817_orbit.csv";
    if (argc > 3) { tidal_scale = atof(argv[3]); }

    Lambda1 = tidal_scale * Lambda1_0;
    Lambda2 = tidal_scale * Lambda2_0;
    lambda1 = Lambda1 * pow(m1, 5);
    lambda2 = Lambda2 * pow(m2, 5);

    mu1_mag = 0.5 * B1_gauss * B_to_code * R1 * R1 * R1;
    mu2_mag = 0.5 * B2_gauss * B_to_code * R2 * R2 * R2;

    // --- positions, spins and magnetic axes
    State y{};
    set3(y, X1, { (m2 / M) * rsc, 0.0, 0.0});
    set3(y, X2, {-(m1 / M) * rsc, 0.0, 0.0});

    Vec3 sh1 = normalized(spin_dir1), sh2 = normalized(spin_dir2);
    set3(y, S1, sh1 * (chi1 * m1 * m1));
    set3(y, S2, sh2 * (chi2 * m2 * m2));

    auto tilted_axis = [](const Vec3& sh, double alpha_deg) {
        Vec3 ref = (fabs(sh[0]) < 0.9) ? Vec3{1.0, 0.0, 0.0} : Vec3{0.0, 1.0, 0.0};
        Vec3 e1 = normalized(cross(sh, ref));
        double a = alpha_deg * M_PI / 180.0;
        return normalized(sh * cos(a) + e1 * sin(a));
    };
    set3(y, MH1, tilted_axis(sh1, alpha1_deg));
    set3(y, MH2, tilted_axis(sh2, alpha2_deg));

    if (USE_EOB) {
        // --- EOB quasi-circular initial data: circular angular momentum + adiabatic radial momentum
        //     rdot = (dj/dt)/(dj/dr),  dj/dt = -Flux/(mu Omega)
        double j = eob_circular_j(rsc), h = 1e-4 * rsc;
        double djdr = (eob_circular_j(rsc + h) - eob_circular_j(rsc - h)) / (2.0 * h);
        Vec3 x = {rsc, 0.0, 0.0}, pc = {0.0, j / rsc, 0.0}, xd, pd; double H, Heff;
        eob_orbital(x, pc, xd, pd, H, Heff);
        double Omega = xd[1] / rsc;
        double rdot = -gw_flux_over_mu(pow(M * Omega, 2.0 / 3.0)) / Omega / djdr;
        EOBPotentials P = eob_potentials(M / rsc);
        double pr = rdot * Heff * H * P.D / (P.A * P.A);
        set3(y, V1, Vec3{pr, j / rsc, 0.0} * (m2 / M));
        set3(y, V2, Vec3{pr, j / rsc, 0.0} * (-m1 / M));
    } else {
    // --- quasi-circular initial velocity
    //     tangential: circular orbit of the full model, v_t^2 = -r (n . a)  (solved by iteration)
    //     radial    : leading-order inspiral velocity  rdot = -(64/5) nu M^3 / r^3
    //     (a Newtonian circular velocity would give the PN orbit an eccentricity ~ 0.1; GW170817 was circular)
    double v_t = sqrt(M / rsc), v_r = -64.0 / 5.0 * nu * pow(M / rsc, 3);
    for (int it = 0; it < 50; ++it) {
        set3(y, V1, Vec3{v_r, v_t, 0.0} * (m2 / M));
        set3(y, V2, Vec3{v_r, v_t, 0.0} * (-m1 / M));
        State d = derivatives(y);
        double a_n = (d[V1] - d[V2]);                 // x-component = radial (n = +x)
        double v_t_new = sqrt(-rsc * a_n);
        if (fabs(v_t_new - v_t) < 1e-15) { v_t = v_t_new; break; }
        v_t = v_t_new;
    }
    set3(y, V1, Vec3{v_r, v_t, 0.0} * (m2 / M));
    set3(y, V2, Vec3{v_r, v_t, 0.0} * (-m1 / M));
    }

    // --- report
    cout << scientific << setprecision(4);
    cout << "GW170817-like BNS: m1 = " << m1_solar << " Msun, m2 = " << m2_solar << " Msun\n";
    cout << "code units: 1 M = " << L0_cm / 1e5 << " km = " << T0_s << " s\n";
    cout << "radii (M): R1 = " << R1 << ", R2 = " << R2 << "   -> contact at r = " << R1 + R2 << " M\n";
    cout << "dynamics: " << (USE_EOB ? "EOB (resummed tides)" : "harmonic PN equations of motion") << "\n";
    cout << "tidal deformabilities: Lambda1 = " << Lambda1 << ", Lambda2 = " << Lambda2
         << ", Lambda_tilde = " << Lambda_tilde(Lambda1, Lambda2) << "\n";
    cout << "|U_tidal|/U_Newton at start: " << tidal_to_newtonian_ratio(rsc)
         << ", at contact: " << tidal_to_newtonian_ratio(R1 + R2) << "\n";
    cout << "B_surface = " << B1_gauss << " G, " << B2_gauss << " G\n";
    cout << "dipole moments: mu1 = " << 0.5 * B1_gauss * pow(R1_km * 1e5, 3) << " G cm^3 (" << mu1_mag << " code)\n";
    cout << "                mu2 = " << 0.5 * B2_gauss * pow(R2_km * 1e5, 3) << " G cm^3 (" << mu2_mag << " code)\n";
    cout << "spin frequencies: f1 = " << chi1 * m1 * m1 / I1 / (2 * M_PI * T0_s) << " Hz, f2 = "
         << chi2 * m2 * m2 / I2 / (2 * M_PI * T0_s) << " Hz\n";
    cout << "|U_mag|/U_Newton at start: " << magnetic_to_newtonian_ratio(y) << "\n";

    // --- integrate until the stars touch
    ofstream out(outname);
    out << setprecision(12);
    out << "# M_total_solar=" << M_total_solar << " m1=" << m1 << " m2=" << m2 << " R1=" << R1 << " R2=" << R2
        << " Lambda1=" << Lambda1 << " Lambda2=" << Lambda2 << " Lambda_tilde=" << Lambda_tilde(Lambda1, Lambda2)
        << " B1_gauss=" << B1_gauss << " B2_gauss=" << B2_gauss
        << " mu1=" << mu1_mag << " mu2=" << mu2_mag
        << " time_unit_s=" << T0_s << " length_unit_km=" << L0_cm / 1e5 << "\n";
    out << "# t,phi_orb,x1,y1,z1,vx1,vy1,vz1,x2,y2,z2,vx2,vy2,vz2,"
           "S1x,S1y,S1z,S2x,S2y,S2z,m1x,m1y,m1z,m2x,m2y,m2z\n";

    double t = 0.0, dt = 1.0, tol = 1e-14, t_max = 1e6, phi = 0.0, max_ratio = 0.0;
    long steps = 0, max_steps = 10000000;
    write_row(out, t, phi, y);

    while (t < t_max && steps < max_steps) {
        Vec3 rvec = get3(y, X1) - get3(y, X2);
        double r = norm(rvec);
        if (r <= R1 + R2) {
            cout << "Contact (r = R1 + R2) at t = " << t << " M = " << t * T0_s << " s\n";
            break;
        }
        double t_old = t;
        Vec3 bv1, bv2; body_velocities(y, bv1, bv2);
        double omega = norm(cross(rvec, bv1 - bv2)) / (r * r);                   // orbital angular frequency
        if (rk4_adaptive_step(y, t, dt, tol)) {
            phi += omega * (t - t_old);
            max_ratio = max(max_ratio, magnetic_to_newtonian_ratio(y));
            write_row(out, t, phi, y);
            steps++;
        }
    }
    out.close();

    cout << "orbits: " << phi / (2 * M_PI) << ",  GW cycles: " << phi / M_PI << "\n";
    cout << "max |U_mag|/U_Newton during inspiral: " << max_ratio << "\n";
    cout << "Simulation complete (" << steps << " steps). Data written to " << outname << "\n";
    return 0;
}
