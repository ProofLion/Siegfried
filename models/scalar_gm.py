"""Scalar GM(1,1) baseline exposed as columns for the trajectory filter."""

from typing import Self

import numpy as np

from models.abstract_grey_model import AbstractGreyModel


class ScalarGM11(AbstractGreyModel):
    def fit(self, observations: np.ndarray) -> Self:
        self.observations = observations[:, 0]
        accumulated = np.cumsum(self.observations)
        background = (accumulated[1:] + accumulated[:-1]) / 2
        design = np.column_stack([-background, np.ones_like(background)])
        self.a, self.b = np.linalg.lstsq(design, self.observations[1:], rcond=None)[0]
        return self

    def predict(self, time: float | np.ndarray) -> np.ndarray:
        elapsed = np.atleast_1d(time) - 1
        # Evaluate the analytic zero-coefficient limit and avoid cancellation near zero.
        response = elapsed if self.a == 0 else -np.expm1(-self.a * elapsed) / self.a
        first = self.observations[0]
        return (first + (self.b - self.a * first) * response)[:, None]

    def correct(self, time: float | np.ndarray) -> np.ndarray:
        elapsed = np.atleast_1d(time) - 1
        return ((self.b - self.a * self.observations[0]) * np.exp(-self.a * elapsed))[:, None]
