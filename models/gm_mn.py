from typing import Self

import numpy as np

from models.abstract_grey_model import AbstractGreyModel

class GM_MN(AbstractGreyModel):
    def __init__(self, m: int, n: int) -> None:
        self.m = m
        self.n = n

    def fit(self, X: np.ndarray) -> Self:
        self.X = X

        accumulated = np.cumsum(X, axis = 0)
        r = (accumulated[1:] + accumulated[:-1]) / 2
        Y = X[1:]
        B = np.column_stack([-r, np.ones_like(r)])
        
        self.a, self.b = np.linalg.lstsq(B, Y, rcond = None)[0]

        return self

    def predict(self, t: int | np.ndarray) -> float | np.ndarray:
        elapsed = t - 1
        # Analytic limit at a = 0 and a stable evaluation when a is near zero.
        response = elapsed if self.a == 0 else -np.expm1(-self.a * elapsed) / self.a
        return self.X[0] + (self.b - self.a * self.X[0]) * response

    def correct(self, t: int | np.ndarray) -> float | np.ndarray:
        return (
            (self.b - self.a * self.X[0])
            * np.exp(-self.a * (t - 1))
        )

