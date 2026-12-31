"""Town04-1 forward simulation around the parked row and one roadside object."""

from geometry import np, physical, VEHICLE_FOOTPRINT
from pathlib import Path

with np.load(Path(__file__).resolve().parents[2] / "assets/forecast.npz") as z:
    initial_pose, base, fixed, ref = z["ego4"], z["base4"], list(z["fixed4"]), z["ref4"]
from qp import QP, gap


def plan(box, cone, pose=None):
    ego = initial_pose if pose is None else pose
    dt = 0.3
    wb = 2.87
    N = 120
    v = 4.5
    ds = v * dt
    h = np.full(N + 1, ego[2])
    for it in range(4):
        mid = (h[1:] + h[:-1]) / 2
        Y = ego[1] + np.r_[0, np.cumsum(ds * np.sin(mid))]
        X = np.interp(Y, base[:, 1], base[:, 0])
        yaw_ref = np.interp(Y, base[:, 1], base[:, 2])

        qp = QP(np.full(N, ds), [X], yaw_ref, 0, 0.05 * dt)
        x = qp.idx
        theta = qp.h
        qp.equal(ego[[0, 2]], (np.array([x[0], theta[0]]), 1))
        qp.step(x, ds, mid, np.cos(mid), -np.sin(mid))
        qp.limit(X - 1.55, X + 1.55, (x, 1))
        qp.limit(np.pi / 2 - 0.25, np.pi / 2 + 0.25, (theta, 1))
        # Stay on the side of each parked vehicle used by the reference drive.
        for l, w in [(-2.37, 1.082), (0.03, 1.082), (2.43, 1.082), (3.78, 0.925)]:
            cy = Y + l * np.sin(h)
            bias = l * (np.cos(h) + np.sin(h) * h)
            lo = np.full(N + 1, -np.inf)
            hi = np.full(N + 1, np.inf)
            for ob in fixed + ([] if box is None else [box]):
                use = (cy >= ob[:, 1].min() - 1.82) & (cy <= ob[:, 1].max() + 1.82)
                px, py = ob.mean(0)
                if px > np.interp(py, base[:, 1], base[:, 0]):
                    hi[use] = np.minimum(hi[use], ob[:, 0].min() - w - 0.10)
                else:
                    lo[use] = np.maximum(lo[use], ob[:, 0].max() + w + 0.10)
            for sign, bound in [(1, hi), (-1, lo)]:
                ix = np.isfinite(bound)

                if ix.any():
                    qp.upper(
                        sign * (bound[ix] - bias[ix]),
                        (x[ix], sign),
                        (theta[ix], -sign * l * np.sin(h[ix])),
                    )
        sol = qp.solve()
        if sol is None:
            raise ValueError("infeasible planter")
        h = sol[theta]
    delta = np.arctan(np.diff(h) * wb / ds)
    angle = v * np.tan(np.repeat(delta, 30)) / wb * 0.01
    yaw = ego[2] + np.cumsum(angle) - angle / 2
    dist = v * 0.01 * np.sinc(angle / 2 / np.pi)
    p = ego + np.vstack(
        [[0, 0, 0], np.cumsum(np.c_[dist * np.cos(yaw), dist * np.sin(yaw), angle], 0)]
    )
    end = np.where(p[:, 1] >= ref[-1, 1])[0][0]
    p = p[: end + 1]
    obs = [cone, *fixed] + ([] if box is None else [box])
    gaps = np.minimum(*[gap(p, b, obs) for b in [physical, VEHICLE_FOOTPRINT]])
    assert min(gaps[1:]) > 0
    return dict(
        path=np.vstack([p[:end:10], p[-1]]).tolist(),
        seconds=float(end * 0.01),
        gap=gaps.tolist(),
        steer=delta[: int(np.ceil(end / 30))].tolist(),
        dt=dt,
        v=v,
    )
