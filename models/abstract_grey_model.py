from abc import ABC
from typing import Self

import numpy as np

class AbstractGreyModel(ABC):
    def fit(self, X: np.ndarray) -> Self:
        return self

    def predict(self, t: float | np.ndarray) -> np.ndarray:
        return np.array([])

    def correct(self, t: float | np.ndarray) -> np.ndarray:
        return np.array([])
