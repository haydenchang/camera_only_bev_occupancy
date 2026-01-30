from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class BEVSpec:
    # Ego frame convention: x forward, y left
    x_min: float = 0.0 # meters (forward)
    x_max: float = 50.0
    y_min: float = -25.0 # meters (right is negative, left is positive)
    y_max: float = 25.0
    resolution: float = 0.5

    @property
    def width(self) -> int:
        return int(np.round((self.x_max - self.x_min) / self.resolution))
    @property
    def height(self) -> int:
        return int(np.round((self.y_max - self.y_min) / self.resolution))

    def meters_to_grid(self, x: np.ndarray, y: np.ndarray):
        """
        Map ego-frame meters (x forward, y left) -> grid indices (row, col)

        row increases as x increases (forward)
        col increases as y increases (left)

        Returns integer arrays (row, col)
        """
        row = np.floor((x - self.x_min) / self.resolution).astype(np.int32)
        col = np.floor((y - self.y_min) / self.resolution).astype(np.int32)
        return row, col

    def in_bounds(self, row: np.ndarray, col: np.ndarray):
        return (row >= 0) & (row < self.height) & (col >= 0) & (col < self.width)