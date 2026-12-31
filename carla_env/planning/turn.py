"""Optimize the Town03 turn against the recorded moving-truck template."""

from geometry import (
    np,
    ref,
    goal,
    truck_pose,
    truck_body,
    rotation,
    moving,
    fixed,
    physical,
    truth,
    VEHICLE_FOOTPRINT,
)
from qp import QP, gap


def plan(poly, car, *, ego, speed, steer, turn_distance=None):
    """Use the pose, speed and steering angle from the same observation as the boxes."""
    # Parameterize the turn with a slow approach. Both strategies use the
    # same speed envelope, road geometry and steering-rate constraints.
    """Anchor the approach to the current pose and track the outgoing reference lane."""
    dt = 0.1
    wb = 2.87
    v = []
    distance = 0
    sv = speed
    # Build an 82 m speed profile. The first 22 m cover the slow approach.
    while distance < 82:
        target = 0.95 if distance < 22 else 3.0
        sv += np.clip(target - sv, -0.096, 0.09)
        v.append(sv)
        distance += sv * dt
    v = np.array(v)
    ds = v * dt
    s = np.r_[0, np.cumsum(ds)]
    N = len(ds)
    if turn_distance is None:
        turn_distance = ego[1] - 147.8
    h0 = -np.pi / 2 - np.clip((s - turn_distance) / 7.2, 0, np.pi / 2)
    # Turn south to west; use the outgoing lane of the published route.
    tx = ego[0] + np.r_[0, np.cumsum(ds * np.cos(h0[:-1]))]
    ty = ego[1] + np.r_[0, np.cumsum(ds * np.sin(h0[:-1]))]
    outgoing = ref[ref[:, 0] < -10][::-1]
    ty += np.clip((s - 19) / 12, 0, 1) * (np.interp(tx, outgoing[:, 0], outgoing[:, 1]) - ty)
    heading = h0.copy()
    X = tx.copy()
    car_local = (car - truck_pose[:2]) @ rotation(-truck_pose[2])
    sol = None
    for it in range(4):
        cx, cy, yaw = moving(X, dt)
        hull = (
            car_local
            @ np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]]).transpose(2, 0, 1)
            + np.c_[cx, cy][:, None, :]
        )

        mid = (heading[1:] + heading[:-1]) / 2
        co = np.cos(mid)
        si = np.sin(mid)
        qp = QP(ds, [tx, ty], h0, np.tan(steer), 0.00799)
        x = qp.idx
        y = x + N + 1
        h = qp.h
        qp.equal(ego, (np.array([x[0], y[0], h[0]]), 1))
        qp.step(x, ds, mid, co, -si)
        qp.step(y, ds, mid, si, co)
        qp.limit(h0 - 0.65, h0 + 0.65, (h, 1))
        qp.limit(-np.pi - 0.05, -np.pi + 0.05, (h[-1:], 1))
        qp.limit(goal[1] - 0.12, goal[1] + 0.12, (y[-1:], 1))
        ch = np.cos(heading)
        sh = np.sin(heading)
        nx = -np.sin(h0)
        ny = np.cos(h0)
        for offset, hw in [(-2.37, 1.082), (0, 1.082), (2.43, 1.082), (3.78, 0.925)]:
            ax = offset * (ch + sh * heading)
            bx = -offset * sh
            ay = offset * (sh - ch * heading)
            by = offset * ch
            qp.upper(-1 - hw - 0.05 - ax, (x, 1), (h, bx))
            qp.upper(
                nx * (ax + 5) + ny * (ay - 146) - hw - 0.06,
                (x, -nx),
                (y, -ny),
                (h, -nx * bx - ny * by),
            )
            est = X + offset * ch
            k = (est < poly[:, 0].max() + 1.45) & (est > poly[:, 0].min() - 1.45)
            if k.any():
                qp.upper(poly[:, 1].min() - hw - 0.10 - ay[k], (y[k], 1), (h[k], by[k]))
            k = (est < fixed[-2, :, 0].max() + 1.5) & (est > fixed[-2, :, 0].min() - 1.5)
            if k.any():
                qp.upper(ay[k] - fixed[-2, :, 1].max() - hw - 0.09, (y[k], -1), (h[k], -by[k]))
            k = (est < hull[:, :, 0].max(1) + 1.5) & (est > hull[:, :, 0].min(1) - 1.5)
            if k.any():
                qp.upper(ay[k] - hull[k, :, 1].max(1) - hw - 0.09, (y[k], -1), (h[k], -by[k]))
            qp.upper(ay - 133.5, (y, -1), (h, -by))
        sol = qp.solve(sol)
        if sol is None:
            raise ValueError("infeasible turn")
        heading = sol[h]
        X = sol[x]
    delta = np.arctan(np.diff(heading) * wb / ds)
    vv, dd = np.repeat(v, 10), np.repeat(delta, 10)
    angle = vv * np.tan(dd) / wb * 0.01
    th = ego[2] + np.cumsum(angle) - angle / 2
    length = vv * 0.01 * np.sinc(angle / (2 * np.pi))
    p = ego + np.vstack(
        ([0, 0, 0], np.cumsum(np.c_[length * np.cos(th), length * np.sin(th), angle], axis=0))
    )
    end = np.flatnonzero(p[:, 0] <= goal[0])[0]
    p = p[: end + 1]
    a = np.vstack([[speed, steer], np.c_[v, delta][: int(np.ceil(end / 10))]])
    gap0 = [
        np.minimum(
            gap(p, physical, [poly, truth, *fixed]),
            gap(p, VEHICLE_FOOTPRINT, [poly, truth, *fixed]),
        )
    ]
    # Replay the lead relative to the same position trigger, holding the final pose.
    lx, ly, h = moving(p[:, 0], 0.01)
    dx, dy = p[:, 0] - lx, p[:, 1] - ly
    rel = np.c_[dx * np.cos(h) + dy * np.sin(h), dy * np.cos(h) - dx * np.sin(h), p[:, 2] - h]
    gaps = (
        gap0[0].tolist()
        + np.minimum(
            *[gap(rel, b, [car_local, truck_body]) for b in (physical, VEHICLE_FOOTPRINT)]
        ).tolist()
    )
    return dict(
        path=p[::10].tolist() + [p[-1].tolist()],
        controls=a[1:].tolist(),
        seconds=float(end * 0.01),
        length=float(length[:end].sum()),
        gap=gaps,
        peak=np.max(abs(a), 0).tolist(),
        rate=(np.max(abs(np.diff(a, axis=0)), 0) / dt).tolist(),
        finish=p[-1].tolist(),
    )
