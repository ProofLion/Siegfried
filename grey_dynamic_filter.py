import numpy as np

from models.abstract_grey_model import AbstractGreyModel

class GDF():
    def __init__(
        self,
        base_model: AbstractGreyModel,
        residual_model: AbstractGreyModel,
        window_size: int,
    ) -> None:
        if window_size <= 0:
            raise ValueError("Window size <= 0")

        self.base_model     = base_model
        self.residual_model = residual_model
        self.window_size    = window_size
        self.history        = np.array([])

    @property
    def ready(self) -> bool:
        return self.history.shape[0] == self.window_size

    def clear(self) -> None:
        self.history = np.array([])

    def update(
        self,
        x: float | np.ndarray,
        axis: int = 0
    ) -> None:
        x = np.atleast_2d(x)

        if self.history.size == 0:
            self.history = x

        else:
            self.history = np.concatenate((self.history, x), axis = axis)

        if self.history.shape[0] > self.window_size:
            self.history = self.history[-self.window_size:]

    def predict(
        self,
        steps_ahead: float | np.ndarray,
        returns_cumsum: bool = False
    ) -> np.ndarray:
        if not self.ready:
            raise ValueError(f"GDF requires {self.window_size} measurements, but only has {len(self.history)}")
        
        X = self.history
        n = X.shape[0]
        t = n + steps_ahead

        self.base_model.fit(X)

        actual = np.cumsum(X, axis = 0) if returns_cumsum else X
        fitted = self.base_model.predict( np.arange(1, n + 1) )

        residuals = actual - fitted

        self.residual_model.fit(residuals)

        def corrected_accumulated(t: float | np.ndarray) -> np.ndarray:
            return self.base_model.predict(t) + self.residual_model.correct(t)

        return corrected_accumulated(t) - corrected_accumulated(t - 1) if returns_cumsum else corrected_accumulated(t)


