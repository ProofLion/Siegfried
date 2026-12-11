from typing import Callable, Self

import numpy as np
from scipy.linalg import expm
from scipy.integrate import quad_vec

from models.abstract_grey_model import AbstractGreyModel

# method from https://arxiv.org/html/2008.00522v3#S3
class GM_MN(AbstractGreyModel):
    def __init__(
        self,
        m: int = 1,
        u: Callable[[float | np.ndarray], np.ndarray] | None = None
    ) -> None:
        self.m = m
        self.u = u

    def _u(self, t):
        return np.atleast_1d(self.u(t)) if self.u else np.zeros(0)

    def fit(
        self,
        X: np.ndarray,
        t: np.ndarray | None = None
    ) -> Self:
        X = np.asarray(X, float)
        X = X[:, None] if X.ndim == 1 else X
        k, d = X.shape
        t = np.arange(1, k + 1, dtype=float) if t is None else np.asarray(t, float)
        self.t1 = t[0]

        dt = np.diff(t)[:, None]
        I = np.vstack([np.zeros((1, d)), np.cumsum(0.5 * dt * (X[1:] + X[:-1]), axis=0)])

        U = np.stack([self._u(ti) for ti in t])
        p = U.shape[1]
        Omega = np.hstack([I[1:], U[1:] - U[0], np.ones((k - 1, 1))])

        if k - 1 < d + p + 1:
            raise ValueError(f"Need at least {d + p + 2} samples, got {k}")

        # original least squares
        # Pi = np.linalg.lstsq(Omega, X[1:], rcond=None)[0]

        # Ridge regularization
        lam = 1e-6 * np.trace(Omega.T @ Omega) / Omega.shape[1]
        Pi = np.linalg.solve(Omega.T @ Omega + lam * np.eye(Omega.shape[1]), Omega.T @ X[1:])

        self.A, self.B, self.eta = Pi[:d].T, Pi[d:d + p].T, Pi[-1]

        return self

    def _x(self, ti: float) -> np.ndarray:
        E = expm(self.A * (ti - self.t1))
        x = E @ self.eta
        if self.B.shape[1]:
            Bu = lambda s: self.B @ self._u(s)
            x = x + Bu(ti) - E @ Bu(self.t1)
            if ti != self.t1:
                f = lambda s: self.A @ expm(self.A * (ti - s)) @ Bu(s)
                x = x + quad_vec(f, self.t1, ti)[0]
        return x

    def predict(self, t: float | np.ndarray) -> np.ndarray:
        t = np.atleast_1d(np.asarray(t, float))
        return np.stack([self._x(ti) for ti in t])

    def correct(self, t: float | np.ndarray) -> np.ndarray:
        return self.predict(t)
