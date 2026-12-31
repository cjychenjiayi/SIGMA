"""Direct sparse form of the frozen replay QPs. State variables precede heading and tan(steer)."""

from pathlib import Path
import numpy as np
import clarabel
import ctypes
from scipy import sparse
from functools import lru_cache
from time import perf_counter

lib = ctypes.CDLL(str(Path(__file__).with_name("gap.so")))
ptr = np.ctypeslib.ndpointer(dtype="float64", flags="C_CONTIGUOUS")
lib.gaps.argtypes = [ctypes.c_int, ptr, ptr, ctypes.c_int, ptr, ptr]
lib.gaps.restype = None


def gap(path, body, polys):
    """Evaluate separating-axis clearances using contiguous arrays for the C++ kernel."""
    p, b, o = [np.ascontiguousarray(x, dtype=np.float64) for x in (path, body, polys)]
    assert p.shape == (len(p), 3) and b.shape == (4, 2) and o.shape == (len(o), 4, 2)
    out = np.empty(len(o))
    lib.gaps(len(p), p, b, len(o), o, out)
    return out


@lru_cache(None)
def objective(n, turn):
    # Explicit steering keeps the Hessian well conditioned on slow turns.
    w, h, r, s = (2, 6, 5, 130) if turn else (1, 7, 12, 200)
    diag = np.r_[np.ones(w * n), np.full(n, h), r + s * np.r_[1, np.full(n - 3, 2), 1]]
    return sparse.diags(
        [diag * 2, np.r_[np.zeros((w + 1) * n), np.full(n - 2, -2 * s)]], [0, 1], format="csc"
    )


class QP:
    def __init__(self, ds, targets, head, prev, rate):
        self.n = n = len(ds) + 1
        self.turn = len(targets) == 2
        self.P = objective(n, self.turn)
        self.q = -2 * np.concatenate([*targets, head * (6 if self.turn else 7), np.zeros(n - 1)])
        self.idx = np.arange(n, dtype=np.int32)
        self.h = self.idx + n * len(targets)
        self.u = self.h[-1] + 1 + self.idx[:-1]
        self.eq = []
        self.ub = []
        self.equal(np.zeros(n - 1), (self.h[1:], 1), (self.h[:-1], -1), (self.u, -ds / 2.87))
        self.limit(-np.tan(0.5), np.tan(0.5), (self.u, 1))
        self.limit(prev - rate, prev + rate, (self.u[:1], 1))
        self.limit(-rate, rate, (self.u[1:], 1), (self.u[:-1], -1))

    def equal(self, b, *terms):
        self.eq.append((b, terms))

    def upper(self, b, *terms):
        self.ub.append((b, terms))

    # Represent a two-sided bound as two inequalities for the solver.
    def limit(self, lo, hi, *terms):
        self.upper(hi, *terms)
        self.upper(-lo, *[(i, -v) for i, v in terms])

    def step(self, i, ds, mid, co, deriv):
        self.equal(
            ds * (co - deriv * mid),
            (i[1:], 1),
            (i[:-1], -1),
            (self.h[1:], -0.5 * ds * deriv),
            (self.h[:-1], -0.5 * ds * deriv),
        )

    def solve(self, seed=None):
        rows = []
        cols = []
        vals = []
        rhs = []
        start = 0
        for group in [self.eq, self.ub]:
            for b, terms in group:
                size = len(terms[0][0])
                ids = self.idx[:size] + start
                rhs.append(b if np.ndim(b) else np.full(size, b))
                for i, v in terms:
                    rows.append(ids)
                    cols.append(i)
                    vals.append(v if np.ndim(v) else np.full(size, v))
                start += size
            if group is self.eq:
                neq = start
        A = sparse.csc_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(start, len(self.q)),
        )
        b = np.concatenate(rhs)
        opts = clarabel.DefaultSettings()
        opts.verbose = False
        opts.max_threads = 1
        opts.tol_gap_rel = 1e-12
        opts.tol_gap_abs = 1e-9
        # A solution of a relaxed convex problem is optimal for the full
        # problem if it passes the complete inequality check.
        keep = None
        if seed is not None:
            slack = b - A @ seed
            keep = slack < 0.03
            keep[:neq] = True
            if self.turn:
                keep[neq + 2 * (self.n - 1) : neq + 4 * (self.n - 1)] = True
        for attempt in range(2):
            mat, rhs = (A, b) if keep is None else (A[keep, :], b[keep])
            cones = [clarabel.ZeroConeT(neq), clarabel.NonnegativeConeT(len(rhs) - neq)]
            res = clarabel.DefaultSolver(self.P, self.q, mat, rhs, cones, opts).solve()
            if res.status == clarabel.SolverStatus.Solved:
                sol = np.array(res.x)
                if keep is None or np.max((A @ sol - b)[~keep], initial=0) <= 1e-9:
                    return sol
            if keep is None:
                if res.status == clarabel.SolverStatus.PrimalInfeasible:
                    return None
                raise RuntimeError(str(res.status))
            keep = None
