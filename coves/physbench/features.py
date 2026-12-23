"""One feature path for both classes: detector input, simple rules and artifact rules."""
from __future__ import annotations

import numpy as np

from coves.physbench.spoofs import coarse_position, velocity, whole_course
from coves.physbench.windows import COG, KM_PER_KNOT_S, LAT, LON, SEC, SOG, local_km


def motion(w: np.ndarray):
    """Per-step implied velocity, mean reported velocity (both knots, east/north) and seconds."""
    dt = np.diff(w[..., SEC], axis=-1)
    implied = np.diff(local_km(w), axis=-2) / (dt[..., None] * KM_PER_KNOT_S)
    v = velocity(w)
    return implied, 0.5 * (v[..., 1:, :] + v[..., :-1, :]), dt


def detector_input(w: np.ndarray) -> np.ndarray:
    """``(N, T, 5)`` windows -> ``(N, T-1, 8)`` float32 in the frame of the net displacement.

    Channels: implied speed along and across the net course, reported speed along and across it
    (all in knots), minutes per step, reported speed along and across minus their window medians,
    and the window's median reported speed.
    """
    implied, reported, dt = motion(w)
    net = local_km(w)[:, -1]
    net = net / np.maximum(np.linalg.norm(net, axis=-1, keepdims=True), 1e-9)
    rot = np.stack([net, np.stack([-net[:, 1], net[:, 0]], -1)], axis=-1)       # (N, 2, 2)
    rep = reported @ rot
    typical = np.broadcast_to(np.median(w[..., SOG], -1)[:, None, None], dt[..., None].shape)
    return np.concatenate([implied @ rot, rep, dt[..., None] / 60.0,
                           rep - np.median(rep, axis=1, keepdims=True), typical], -1).astype(np.float32)


def simple_rules(w: np.ndarray) -> dict[str, np.ndarray]:
    """Untrained scores that a harbour analyst could compute. Higher means more suspicious."""
    implied, reported, _ = motion(w)
    gap = np.linalg.norm(implied - reported, axis=-1)
    sog = w[..., SOG]
    dv = np.abs(np.diff(sog, axis=-1))
    turn = np.abs(np.mod(np.diff(w[..., COG], axis=-1) + 180.0, 360.0) - 180.0)
    imp_speed = np.linalg.norm(implied, axis=-1)
    km = local_km(w)
    path = np.linalg.norm(np.diff(km, axis=-2), axis=-1).sum(-1)
    net = np.linalg.norm(km[:, -1], axis=-1)
    z = np.linspace(-1.0, 1.0, sog.shape[-1])
    centred = sog - sog.mean(-1, keepdims=True)
    line = centred - (centred @ z / (z @ z))[:, None] * z
    change = np.diff(sog, axis=-1)
    change = change - change.mean(-1, keepdims=True)
    lag = (change[:, 1:] * change[:, :-1]).sum(-1) / np.maximum((change ** 2).sum(-1), 1e-9)
    return {
        "motion_gap_mean": gap.mean(-1), "motion_gap_max": gap.max(-1),
        "speed_max": sog.max(-1), "speed_range": np.ptp(sog, axis=-1), "speed_sd": sog.std(-1),
        "speed_step_mean": dv.mean(-1), "speed_step_max": dv.max(-1),
        "turn_mean": turn.mean(-1), "turn_max": turn.max(-1), "turn_median": np.median(turn, -1),
        "implied_speed_range": np.ptp(imp_speed, axis=-1), "path_over_net": path / (net + 0.1),
        "distinct_speeds": (np.diff(np.sort(sog, axis=-1), axis=-1) > 0.05).sum(-1) + 1.0,
        "speed_line_residual": line.std(-1), "speed_change_lag1": lag + 1.0,
    }


def artifact_rules(w: np.ndarray) -> dict[str, np.ndarray]:
    """Marks of processing that say nothing about behaviour. Each must score 0.5.

    The off-grid, repeated-fix, time and origin rules hold by construction or through the filter and
    only confirm that rounding and the filter ran. The other six can fail.
    """
    implied, reported, _ = motion(w)
    gap = np.linalg.norm(implied - reported, axis=-1)
    digit = np.round(np.abs(w[..., [LAT, LON]]) * 1e5).astype(np.int64) % 5
    def off_grid(v, scale):
        return np.abs(v * scale - np.round(v * scale)).max(-1)
    repeat = (np.diff(w[..., LAT], axis=-1) == 0) & (np.diff(w[..., LON], axis=-1) == 0)
    return {
        "off_grid_lat": np.round(off_grid(w[..., LAT], 1e5), 3),
        "off_grid_lon": np.round(off_grid(w[..., LON], 1e5), 3),
        "off_grid_speed": np.round(off_grid(w[..., SOG], 10), 3),
        "off_grid_course": np.round(off_grid(w[..., COG], 10), 3),
        "repeated_fixes": -repeat.sum(-1).astype(float),
        "time_steps": np.diff(w[..., SEC], axis=-1).mean(-1),
        "whole_degree_course": -whole_course(w).astype(float),
        "coarse_position_grid": -coarse_position(w).astype(float),
        "position_digit_share": -np.isin(digit, (0, 2, 3)).mean((-1, -2)),
        "motion_gap_median": np.median(gap, -1), "motion_gap_first": gap[:, 0], "motion_gap_last": gap[:, -1],
        "start_at_origin": np.linalg.norm(local_km(w)[:, 0], axis=-1),
    }
