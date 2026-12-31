"""Solve one Town06 bypass candidate with the chosen obstacle-side constraints."""

from geometry import np, physical, VEHICLE_FOOTPRINT
from qp import QP, gap


def candidate(n, frame, polys, above, ref, cruise):
    # Fixed obstacle ordering only for this straight Town06 segment. Try each
    # side of the barrier and the second vehicle group. Validate both bodies.
    """Solve a bypass on the specified sides and check clearance along the dense path."""
    x0, y0, h0 = frame["ego_state_map"]
    v0 = frame["ego_speed_mps"]
    d0 = frame["initial_steer_rad"]
    dt = 0.1
    wb = 2.87
    N = int((229 - x0) / cruise / dt)
    v = v0 + np.clip(cruise - v0, -0.085 * np.arange(1, N + 1), 0.085 * np.arange(1, N + 1))
    ds = v * dt
    heading = np.full(N + 1, 0.0)
    heading[0] = h0
    # Warm-start each refinement with the preceding solution.
    sol = None
    for _ in range(3):
        x = x0 + np.r_[0, np.cumsum(ds * np.cos(heading[:-1]))]

        target = np.interp(x, ref[:, 0], ref[:, 1])
        qp = QP(ds, [target], np.zeros(N + 1), np.tan(d0), 0.01498)
        y = qp.idx
        h = qp.h
        qp.equal(np.array([y0, h0]), (np.array([y[0], h[0]]), 1))
        qp.limit(-0.54, 0.54, (h, 1))
        qp.equal(
            ds * (np.sin(heading[:-1]) - np.cos(heading[:-1]) * heading[:-1]),
            (y[1:], 1),
            (y[:-1], -1),
            (h[:-1], -ds * np.cos(heading[:-1])),
        )
        # Check several longitudinal offsets along the car. Each pair gives
        # the offset and the corresponding half-width in metres.
        for offset, hw in [(-2.37, 1.082), (0.03, 1.082), (2.43, 1.082), (3.78, 0.925)]:
            X = x + offset * np.cos(heading)
            lo = np.full(N + 1, -152 + hw + 0.13)
            hi = np.full(N + 1, -134 - hw - 0.13)
            for k, p in enumerate(polys[:-2]):
                use = (X >= p[:, 0].min() - 1.45) & (X <= p[:, 0].max() + 1.45)
                if k in above:
                    lo[use] = np.maximum(lo[use], p[:, 1].max() + hw + 0.12)
                else:
                    hi[use] = np.minimum(hi[use], p[:, 1].min() - hw - 0.12)

            bias = offset * (np.sin(heading) - np.cos(heading) * heading)
            if np.any(lo > hi):
                return
            qp.limit(lo - bias, hi - bias, (y, 1), (h, offset * np.cos(heading)))
        sol = qp.solve(sol)
        if sol is None:
            return
        heading = sol[h]
    cost = (
        np.sum((sol[y] - target) ** 2)
        + 7 * np.sum(heading**2)
        + 12 * np.sum(sol[qp.u] ** 2)
        + 200 * np.sum(np.diff(sol[qp.u]) ** 2)
    )
    delta = np.arctan(wb * np.diff(heading) / ds)
    # Ackermann replay with the same zero-order held Euler step as forward_sim_utils.
    path = np.c_[
        x0 + np.r_[0, np.cumsum(ds * np.cos(heading[:-1]))],
        y0 + np.r_[0, np.cumsum(ds * np.sin(heading[:-1]))],
        heading,
    ]
    hit = np.flatnonzero(path[:, 0] >= 220)
    if not len(hit):
        return
    end = int(hit[0])
    path = path[: end + 1]
    v = v[:end]
    delta = delta[:end]
    dense = np.column_stack(
        [np.interp(np.arange(10 * end + 1) / 10, np.arange(end + 1), z) for z in path.T]
    )
    gaps = np.minimum(gap(dense, physical, polys), gap(dense, VEHICLE_FOOTPRINT, polys))
    if min(gaps) < 0.01:
        return
    u = np.c_[v, delta]
    rates = np.max(np.abs(np.diff(np.vstack(([v0, d0], u)), axis=0)), 0) / dt
    assert (
        rates[0] <= 1.00001
        and rates[1] <= 0.15001
        and max(abs(delta)) <= 0.50001
        and v.min() >= 0.5
        and v.max() <= 8
    )
    return dict(
        states=path.tolist(),
        control=u.tolist(),
        cost=float(cost),
        max_rates=rates.tolist(),
        steer=float(max(abs(delta))),
        road=float(min(gaps[-2:])),
        min_gap=float(min(gaps)),
        above=sorted(above),
        travel=float(sum(v) * dt),
        time=end * dt,
        cruise=cruise,
    )
