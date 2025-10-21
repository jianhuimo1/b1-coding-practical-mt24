from __future__ import annotations
from dataclasses import dataclass

class PDController:
    """Simple discrete-time PD controller.

    u[t] = kp * e[t] + kd * (e[t] - e[t-1])
    """
    def __init__(self, kp: float = 0.15, kd: float = 0.6):
        self.kp = kp
        self.kd = kd
        self._last_error = 0.0

    def reset(self):
        self._last_error = 0.0

    def compute(self, reference: float, observation: float) -> float:
        e = reference - observation
        de = e - self._last_error
        u = self.kp * e + self.kd * de
        self._last_error = e
        return u
