"""Spoofs for the physical benchmark.

A careful spoofer is modelled as an added velocity u(t) in knots. Reported velocity becomes V + u
and position moves by the time integral of u, so position, speed and course always agree. The
difficulty knob is the peak of |u|, called the budget. It is capped at half of the vessel's median
speed, so a label of b knots means "up to b". Every spoofed window is rounded to the reporting grid
of its own source window and must pass the curation filter.

Training mechanisms:  drift (any direction), along (speed only), cross (course only), all smooth.
Held-out families:    offset_hold, detour, weave, slowdown, dogleg.
Abrupt mechanisms:    speed_step, course_step, position_jump. They match the smooth ones in peak added
                      speed and in consistency, and not in displacement or duration (see ``matched``).
New abrupt shapes:    diag_step and box change velocity between two fixes, like the abrupt mechanisms, and
                      ramp_step reaches a speed step over 2 to 5 fixes. No arm trains on them.
Control:              constant. One velocity is added to every fix, so the added velocity has no shape in time.
Outside family:       dead_reckoning. The vessel reports a constant speed and course from some
                      point on. It is not an added smooth velocity and has no budget.
Hand-coded spoofs:    speed_spike, heading_jump, teleport. They change one field and leave the rest,
                      so they contradict themselves, as in the first benchmark.
"""
from __future__ import annotations

import numpy as np

from coves.physbench.windows import COG, KM_PER_DEG, KM_PER_KNOT_S, LAT, LON, SEC, SOG, passes_filter

TRAIN_SMOOTH = ("drift", "along", "cross")
HELD_OUT = ("offset_hold", "detour", "weave", "slowdown", "dogleg")
HAND = ("speed_spike", "heading_jump", "teleport")
ABRUPT = ("speed_step", "course_step", "position_jump")
OUTSIDE = ("dead_reckoning",)
NEW_ABRUPT = ("diag_step", "box", "ramp_step")
CONSTANT = ("constant",)
TRAIN_BUDGET = (0.5, 4.0)
# New families go at the end, so that the draws of the earlier ones never change.
FAMILY_ID = {f: i for i, f in enumerate((*TRAIN_SMOOTH, *HELD_OUT, *HAND, "white", *ABRUPT, *OUTSIDE, *NEW_ABRUPT, *CONSTANT))}


def round_like_ais(w: np.ndarray) -> np.ndarray:
    """1e-5 degrees, 0.1 knots and 0.1 degrees of course in [0, 360)."""
    out = w.copy()
    out[..., [LAT, LON]] = np.round(out[..., [LAT, LON]], 5)
    out[..., SOG] = np.round(np.maximum(out[..., SOG], 0.0), 1)
    out[..., COG] = np.round(np.mod(out[..., COG], 360.0), 1) % 360.0
    return out


def coarse_minute(v: np.ndarray) -> np.ndarray:
    """Snap degrees to the 0.001-minute grid that some transponders use, printed to 5 decimals."""
    return np.round(np.round(v * 60000.0) / 60000.0, 5)


def coarse_position(w: np.ndarray) -> np.ndarray:
    """True for windows whose every latitude and longitude lies on the 0.001-minute grid."""
    p = w[..., [LAT, LON]]
    return (np.abs(p - coarse_minute(p)) < 1e-9).all((-1, -2))


def whole_course(w: np.ndarray) -> np.ndarray:
    """True for windows whose every course is a whole degree."""
    return (w[..., COG] == np.round(w[..., COG])).all(-1)


def round_like_source(out: np.ndarray, source: np.ndarray) -> np.ndarray:
    """Round one spoofed window to AIS precision and to the coarser grid of its source, if any."""
    out = round_like_ais(out)
    if coarse_position(source):
        out[..., [LAT, LON]] = coarse_minute(out[..., [LAT, LON]])
    if whole_course(source):
        out[..., COG] = np.round(out[..., COG]) % 360.0
    return out


def velocity(w: np.ndarray) -> np.ndarray:
    """Reported velocity in knots, east and north: ``(..., T, 5)`` -> ``(..., T, 2)``."""
    c = np.radians(w[..., COG])
    return np.stack([w[..., SOG] * np.sin(c), w[..., SOG] * np.cos(c)], axis=-1)


def _smooth(tau, rng):
    s = sum(rng.uniform(0.5, 1.0) * np.sin(2 * np.pi * (rng.uniform(0.5, 1.5) * tau + rng.random()))
            for _ in range(3))
    return s


def _direction(w):
    """Unit vector along the vessel's own motion, from a 9-point running mean of velocity."""
    v = velocity(w)
    k = np.ones(9)
    n = np.convolve(np.ones(len(v)), k, "same")
    m = np.stack([np.convolve(v[:, i], k, "same") / n for i in range(2)], -1)
    return m / np.maximum(np.linalg.norm(m, axis=-1, keepdims=True), 1e-6), m


def _pulse(tau, start, length):
    """Raised-cosine pulse on [start, start + length]."""
    z = (tau - start) / length
    return np.where((z > 0) & (z < 1), 0.5 * (1 - np.cos(2 * np.pi * z)), 0.0)


def _shape(w, family, rng) -> np.ndarray:
    """The added velocity before scaling, ``(T, 2)``."""
    tau = (w[:, SEC] - w[0, SEC]) / (w[-1, SEC] - w[0, SEC])
    ang = rng.uniform(0, 2 * np.pi)
    fixed = np.array([np.cos(ang), np.sin(ang)])
    if family == "drift":
        return np.stack([_smooth(tau, rng), _smooth(tau, rng)], -1)
    if family == "along":
        return _smooth(tau, rng)[:, None] * _direction(w)[0]
    if family == "cross":
        return _smooth(tau, rng)[:, None] * _direction(w)[0] @ np.array([[0.0, 1.0], [-1.0, 0.0]])
    if family in ("speed_step", "course_step"):
        step = (tau >= rng.uniform(0.2, 0.8)).astype(float)[:, None] * rng.choice([-1.0, 1.0])
        d = _direction(w)[0]
        return step * (d if family == "speed_step" else d @ np.array([[0.0, 1.0], [-1.0, 0.0]]))
    if family == "position_jump":
        return (np.arange(len(tau)) == rng.integers(1, len(tau) - 1)).astype(float)[:, None] * fixed
    if family == "constant":
        return np.tile(fixed, (len(tau), 1))
    if family == "white":
        return rng.standard_normal((len(tau), 2))
    if family == "diag_step":
        return (tau >= rng.uniform(0.2, 0.8)).astype(float)[:, None] * fixed
    if family == "box":
        start, length = rng.uniform(0.2, 0.6), rng.uniform(0.1, 0.3)
        return ((tau >= start) & (tau < start + length)).astype(float)[:, None] * fixed
    if family == "ramp_step":
        first, fixes = int(rng.integers(len(tau) // 5, 4 * len(tau) // 5)), int(rng.integers(2, 6))
        ramp = np.clip((np.arange(len(tau)) - first) / fixes, 0.0, 1.0)
        return ramp[:, None] * rng.choice([-1.0, 1.0]) * _direction(w)[0]
    if family == "offset_hold":
        return _pulse(tau, rng.uniform(0.15, 0.65), 0.2)[:, None] * fixed
    if family == "detour":
        z = (tau - rng.uniform(0.3, 0.7)) / 0.12
        return (-z * np.exp(-0.5 * z ** 2))[:, None] * fixed
    if family == "weave":
        return np.cos(2 * np.pi * (rng.uniform(2, 4) * tau + rng.random()))[:, None] * fixed
    if family == "slowdown":
        return -_pulse(tau, rng.uniform(0.1, 0.5), rng.uniform(0.25, 0.4))[:, None] * _direction(w)[0]
    if family == "dogleg":
        turn = rng.choice([-1.0, 1.0]) * np.pi / 2
        rot = np.array([[np.cos(turn), np.sin(turn)], [-np.sin(turn), np.cos(turn)]])
        ramp = np.clip((tau - rng.uniform(0.25, 0.65)) / 0.05, 0.0, 1.0)
        return ramp[:, None] * (_direction(w)[1] @ rot)
    raise ValueError(f"unknown family {family!r}")


def add_velocity(w: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Report V + u and move position by the integral of u (trapezoid rule), then round."""
    out = w.copy()
    v = velocity(w) + u
    dt = np.diff(w[:, SEC])
    offset = np.zeros_like(u)
    offset[1:] = np.cumsum(0.5 * (u[1:] + u[:-1]) * dt[:, None], axis=0) * KM_PER_KNOT_S
    touched = (u != 0).any(-1)
    out[:, LON] += offset[:, 0] / (np.cos(np.radians(w[0, LAT])) * KM_PER_DEG)
    out[:, LAT] += offset[:, 1] / KM_PER_DEG
    out[touched, SOG] = np.linalg.norm(v[touched], axis=-1)
    out[touched, COG] = np.degrees(np.arctan2(v[touched, 0], v[touched, 1]))
    return round_like_source(out, w)


def _dead_reckoning(w, rng):
    """From a random fix on, report constant speed and course and the positions they imply."""
    i = int(rng.integers(len(w) // 5, len(w) // 2))
    v = velocity(w)
    target = np.broadcast_to(v[max(0, i - 5):i + 1].mean(0), v.shape)
    out = add_velocity(w, np.where(np.arange(len(w))[:, None] > i, target - v, 0.0))
    return out


def _hand(w, family, rng):
    out, i = w.copy(), int(rng.integers(1, len(w) - 1))
    if family == "speed_spike":
        out[i, SOG] = min(max(w[i, SOG], 1.0) * rng.uniform(2.0, 5.0), 60.0)
    elif family == "heading_jump":
        out[i:, COG] += 180.0
    else:
        ang = rng.uniform(0, 2 * np.pi)
        room = MAX_JUMP_SHARE * 120.0 / 3600.0 * (w[i, SEC] - w[i - 1, SEC])
        size = rng.uniform(0.3, 1.0) * room
        out[i:, LON] += size * np.cos(ang) / (np.cos(np.radians(w[0, LAT])) * KM_PER_DEG)
        out[i:, LAT] += size * np.sin(ang) / KM_PER_DEG
    return round_like_source(out, w)


MAX_JUMP_SHARE = 0.7        # a teleport uses at most this share of the 120 km/h curation limit


def spoof_window(w: np.ndarray, family: str, budget: float, rng: np.random.Generator):
    """One spoofed window, or None when no version passes the filter or differs from ``w``."""
    if family in HAND or family in OUTSIDE:
        out = _hand(w, family, rng) if family in HAND else _dead_reckoning(w, rng)
        return out if passes_filter(out[None])[0] and not np.array_equal(out, w) else None
    shape = _shape(w, family, rng)
    peak = np.linalg.norm(shape, axis=-1).max()
    size = min(budget, 0.5 * float(np.median(w[:, SOG])))
    if peak <= 0 or size <= 0:
        return None
    for _ in range(4):
        out = add_velocity(w, shape * (size / peak))
        if passes_filter(out[None])[0] and not np.array_equal(out, w):
            return out
        size *= 0.5
    return None


def make_spoofs(windows: np.ndarray, families, key: tuple[int, ...], budget=None):
    """Spoof every window with a family drawn from ``families``: (spoofed, kept mask, family names).

    ``key`` seeds the draws through numpy's SeedSequence, so different studies, splits and tests
    never share a draw. ``budget`` is a fixed peak in knots, or None for a uniform training draw.
    """
    out, kept, names = windows.copy(), np.zeros(len(windows), bool), []
    for i, w in enumerate(windows):
        rng = np.random.default_rng(np.random.SeedSequence([*key, i]))
        fam = families[int(rng.integers(len(families)))]
        b = float(rng.uniform(*TRAIN_BUDGET)) if budget is None else float(budget)
        s = spoof_window(w, fam, b, rng)
        names.append(fam)
        if s is not None:
            out[i], kept[i] = s, True
    return out, kept, np.array(names)
