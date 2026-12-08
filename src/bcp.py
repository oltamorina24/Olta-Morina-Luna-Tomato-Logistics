"""
Dinamika BCP (Bi-Circular Problem: Toka + Hena + Dielli) dhe vleresuesi lokal
per problemin "Trajectory Matching" te SPOC-4 Luna Tomato Logistics.

KUJDES: Kodi zyrtar i vleresimit (UDP) nuk eshte ne GitHub; ky eshte rindertim
sipas pershkrimit te sfides. Supozimet jane te shenuara me "SUPOZIM".
Para dorezimit, kontrollo me UDP zyrtar (shih check_official.py).
"""
import math

import numpy as np
from numba import njit
from scipy.integrate import solve_ivp

# ---- Parametrat (njesi pa dimension) ----
# Vlerat si ne kodin ZYRTAR (udp): mu = MU_MOON/(MU_MOON+MU_EARTH), mu_s = MU_SUN/(MU_MOON+MU_EARTH)
MU_EARTH_SI = 398600435507000.0
MU_MOON_SI = 4902800118000.0
MU_SUN_SI = 1.32712440041279419e20
MU = MU_MOON_SI / (MU_MOON_SI + MU_EARTH_SI)
MU_S = MU_SUN_SI / (MU_MOON_SI + MU_EARTH_SI)   # (README thote 3.329e5, por kodi zyrtar perdor kete)
RHO_S = 3.88811143e2
OM_S = -9.25195985e-01

L_UNIT = 3.84405000e8      # m
T_UNIT = 3.7567696752e5    # s
V_UNIT = L_UNIT / T_UNIT   # m/s
DAY = 86400.0 / T_UNIT     # 1 dite ne njesi pa dimension

M_WET, M_DRY, ISP, G0 = 5000.0, 500.0, 311.0, 9.80665
HORIZON_DAYS = 200.0

# KUJDES: kodi zyrtar i llogarit elementet (a,e,i) ne SI me MU_EARTH / MU_MOON reale,
# qe NUK jane te njejta me (1-mu) dhe mu ne njesite pa dimension (T nuk eshte konsistent).
# Prandaj per elementet perdorim parametrat "ekuivalente":
MU_E = MU_EARTH_SI * T_UNIT ** 2 / L_UNIT ** 3
MU_M = MU_MOON_SI * T_UNIT ** 2 / L_UNIT ** 3
R_EARTH_POS = np.array([-MU, 0.0, 0.0])
R_MOON_POS = np.array([1.0 - MU, 0.0, 0.0])
R_EARTH = (6378137.0 + 99000.0) / L_UNIT   # si ne kodin zyrtar
R_MOON = (1737400.0 + 30000.0) / L_UNIT

# Elementet Kepleriane llogariten me shpejtesi INERCIALE (v + w x r), si ne kodin zyrtar.
INERTIAL_ELEMENTS = True

RTOL = 1e-13
ATOL = 1e-13


@njit(cache=True)
def _rhs(t, s):
    x, y, z, vx, vy, vz = s[0], s[1], s[2], s[3], s[4], s[5]
    r1 = math.sqrt((x + MU) ** 2 + y * y + z * z)
    r2 = math.sqrt((x + MU - 1.0) ** 2 + y * y + z * z)
    cs, ss = math.cos(OM_S * t), math.sin(OM_S * t)
    xs, ys = RHO_S * cs, RHO_S * ss
    rs = math.sqrt((x - xs) ** 2 + (y - ys) ** 2 + z * z)
    r13, r23, rs3 = r1 ** 3, r2 ** 3, rs ** 3
    k = MU_S / RHO_S ** 2
    ax = 2 * vy + x - (1 - MU) * (x + MU) / r13 - MU * (x + MU - 1) / r23 - MU_S * (x - xs) / rs3 - k * cs
    ay = -2 * vx + y - (1 - MU) * y / r13 - MU * y / r23 - MU_S * (y - ys) / rs3 - k * ss
    az = -(1 - MU) * z / r13 - MU * z / r23 - MU_S * z / rs3
    out = np.empty(6)
    out[0], out[1], out[2], out[3], out[4], out[5] = vx, vy, vz, ax, ay, az
    return out


def rhs(t, s):
    return _rhs(t, s)


def propagate(s0, t0, dt, dense=False, events=None):
    """Propagon gjendjen s0 nga koha t0 per kohezgjatje dt (mund te jete negative)."""
    sol = solve_ivp(rhs, (t0, t0 + dt), np.asarray(s0, float), method="DOP853",
                    rtol=RTOL, atol=ATOL, dense_output=dense, events=events)
    return sol


def min_dist(sol, center, n=4000):
    ts = np.linspace(sol.t[0], sol.t[-1], n)
    ys = sol.sol(ts)
    d = np.sqrt((ys[0] - center[0]) ** 2 + ys[1] ** 2 + ys[2] ** 2)
    return d.min()


# ---------- Elementet Kepleriane ----------
def to_rel(state, center):
    r = state[:3] - center
    v = state[3:6].copy()
    if INERTIAL_ELEMENTS:
        v = v + np.array([-r[1], r[0], 0.0])  # + w x r, w = z
    return r, v


def from_rel(r, v, center):
    if INERTIAL_ELEMENTS:
        v = v - np.array([-r[1], r[0], 0.0])
    return np.concatenate([r + center, v])


def aei(r, v, mu):
    rn = np.linalg.norm(r)
    v2 = v @ v
    a = 1.0 / (2.0 / rn - v2 / mu)
    h = np.cross(r, v)
    hn = np.linalg.norm(h)
    evec = np.cross(v, h) / mu - r / rn
    e = np.linalg.norm(evec)
    i = math.acos(max(-1.0, min(1.0, h[2] / hn)))
    return a, e, i


def kep2cart(a, e, i, raan, argp, nu, mu):
    p = a * (1 - e * e)
    rn = p / (1 + e * math.cos(nu))
    r_pf = np.array([rn * math.cos(nu), rn * math.sin(nu), 0.0])
    v_pf = math.sqrt(mu / p) * np.array([-math.sin(nu), e + math.cos(nu), 0.0])
    cO, sO, cw, sw, ci, si = math.cos(raan), math.sin(raan), math.cos(argp), math.sin(argp), math.cos(i), math.sin(i)
    R = np.array([
        [cO * cw - sO * sw * ci, -cO * sw - sO * cw * ci, sO * si],
        [sO * cw + cO * sw * ci, -sO * sw + cO * cw * ci, -cO * si],
        [sw * si, cw * si, ci],
    ])
    return R @ r_pf, R @ v_pf


def closest_orbit_velocity(r, v_ref, a, e, i, mu, slack=1e-14):
    """
    Ne poziten r, gjen shpejtesine v (te gjitha zgjidhjet) qe jep orbiten me (a,e,i)
    dhe kthen ate me te aferten me v_ref. Kthen (v, |v-v_ref|) ose (None, inf).
    """
    rn = np.linalg.norm(r)
    s2 = mu * (2.0 / rn - 1.0 / a)
    H = math.sqrt(mu * a * (1 - e * e))
    vperp = H / rn
    vr2 = s2 - vperp * vperp
    if s2 <= 0 or vr2 < -slack * s2:
        return None, math.inf
    vr = math.sqrt(max(vr2, 0.0))
    rh = r / rn
    # baza ortonormale pingul me r
    tmp = np.array([0.0, 0.0, 1.0]) if abs(rh[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = tmp - (tmp @ rh) * rh
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(rh, e1)
    # (rh x u)_z = cos(i),  u = cos(phi) e1 + sin(phi) e2
    A = np.cross(rh, e1)[2]
    B = np.cross(rh, e2)[2]
    R = math.hypot(A, B)
    ci = math.cos(i)
    if R < abs(ci) - 1e-15:
        return None, math.inf
    base = math.atan2(B, A)
    dphi = math.acos(max(-1.0, min(1.0, ci / R)))
    best, bd = None, math.inf
    for phi in (base + dphi, base - dphi):
        u = math.cos(phi) * e1 + math.sin(phi) * e2
        for sgn in (1.0, -1.0):
            v = sgn * vr * rh + vperp * u
            d = np.linalg.norm(v - v_ref)
            if d < bd:
                best, bd = v, d
    return best, bd


# ---------- Masa dhe fitness ----------
def delivered_mass(dv_tot_nd):
    return M_WET * math.exp(-dv_tot_nd * V_UNIT / (ISP * G0)) - M_DRY


def eval_transfer(chunk, earth, moon, ltl, tol=1e-6, check_impacts=True, verbose=False):
    """Vlereson nje transfer (21 vlera). Kthen (masa_e_dorezuar, info)."""
    e_id, l_id, d_id = int(chunk[0]), int(chunk[1]), int(chunk[2])
    t0 = chunk[3]
    s = np.array(chunk[4:10], float)
    dv0, dv1, dv2 = np.array(chunk[10:13]), np.array(chunk[13:16]), np.array(chunk[16:19])
    T1, T2 = chunk[19], chunk[20]
    if T1 < 0 or T2 < 0:
        return 0.0, "kohe negative"
    ae, ee, ie = earth[e_id]
    al, el, il = moon[l_id]
    r, v = to_rel(s, R_EARTH_POS)
    a, e, i = aei(r, v, MU_E)
    if abs(a - ae) > tol or abs(e - ee) > tol or abs(i - ie) > tol:
        return 0.0, f"orbita e Tokes nuk perputhet: da={a-ae:.2e} de={e-ee:.2e} di={i-ie:.2e}"
    s = s.copy(); s[3:] += dv0
    sol1 = propagate(s, t0, T1, dense=True) if T1 > 0 else None
    if sol1 is not None:
        s = sol1.y[:, -1].copy()
    s[3:] += dv1
    sol2 = propagate(s, t0 + T1, T2, dense=True) if T2 > 0 else None
    if sol2 is not None:
        s = sol2.y[:, -1].copy()
    s[3:] += dv2
    if check_impacts:
        for sol in (sol1, sol2):
            if sol is None:
                continue
            if min_dist(sol, R_EARTH_POS) < R_EARTH or min_dist(sol, R_MOON_POS) < R_MOON:
                return 0.0, "perplasje me Token/Henen"
    r, v = to_rel(s, R_MOON_POS)
    a, e, i = aei(r, v, MU_M)
    if abs(a - al) > tol or abs(e - el) > tol or abs(i - il) > tol:
        return 0.0, f"orbita e Henes nuk perputhet: da={a-al:.2e} de={e-el:.2e} di={i-il:.2e}"
    dv = np.linalg.norm(dv0) + np.linalg.norm(dv1) + np.linalg.norm(dv2)
    m_l = delivered_mass(dv)
    dT = (T1 + T2) / DAY
    cap = (HORIZON_DAYS - dT) * ltl[l_id, d_id]
    return max(0.0, min(m_l, cap)), f"OK dV={dv*V_UNIT:.1f} m/s, m_l={m_l:.1f}, dT={dT:.2f} d, cap={cap:.1f}"


def load_problem(data_dir):
    E = np.loadtxt(f"{data_dir}/Earth_orbits.txt", comments="#")
    M = np.loadtxt(f"{data_dir}/Moon_orbits.txt", comments="#")
    C = np.loadtxt(f"{data_dir}/LTL.txt", comments="#")
    earth = {int(r[0]): (r[1] / L_UNIT, r[2], r[3]) for r in E}
    moon = {int(r[0]): (r[1] / L_UNIT, r[2], r[3]) for r in M}
    nl, nd = int(C[:, 0].max()) + 1, int(C[:, 1].max()) + 1
    ltl = np.zeros((nl, nd))
    ltl[C[:, 0].astype(int), C[:, 1].astype(int)] = C[:, 2]
    return earth, moon, ltl


def evaluate_vector(x, earth, moon, ltl, verbose=True):
    """Fitness e plote (pozitive) per vektorin 8400-dimensional."""
    x = np.asarray(x, float).reshape(-1, 21)
    used_e, used_l, used_d = set(), set(), set()
    total = 0.0
    for k, ch in enumerate(x):
        if ch[0] < 0:
            continue
        e, l, d = int(ch[0]), int(ch[1]), int(ch[2])
        if e in used_e or l in used_l or d in used_d:
            if verbose:
                print(f"[{k}] PAVLEFSHME: id e perseritur ({e},{l},{d})")
            return 0.0
        used_e.add(e); used_l.add(l); used_d.add(d)
        m, info = eval_transfer(ch, earth, moon, ltl)
        if verbose:
            print(f"[{k}] e={e} l={l} d={d}: {m:.2f} kg  ({info})")
        total += m
    return total
