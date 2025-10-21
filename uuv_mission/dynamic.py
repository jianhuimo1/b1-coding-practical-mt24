from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import matplotlib.pyplot as plt
from .terrain import generate_reference_and_limits

class Submarine:
    def __init__(self):

        self.mass = 1
        self.drag = 0.1
        self.actuator_gain = 1

        self.dt = 1 # Time step for discrete time simulation

        self.pos_x = 0
        self.pos_y = 0
        self.vel_x = 1 # Constant velocity in x direction
        self.vel_y = 0


    def transition(self, action: float, disturbance: float):
        self.pos_x += self.vel_x * self.dt
        self.pos_y += self.vel_y * self.dt

        force_y = -self.drag * self.vel_y + self.actuator_gain * (action + disturbance)
        acc_y = force_y / self.mass
        self.vel_y += acc_y * self.dt

    def get_depth(self) -> float:
        return self.pos_y
    
    def get_position(self) -> tuple:
        return self.pos_x, self.pos_y
    
    def reset_state(self):
        self.pos_x = 0
        self.pos_y = 0
        self.vel_x = 1
        self.vel_y = 0
    
class Trajectory:
    def __init__(self, position: np.ndarray):
        self.position = position  
        
    def plot(self):
        plt.plot(self.position[:, 0], self.position[:, 1])
        plt.show()

    def plot_completed_mission(self, mission: Mission):
        x_values = np.arange(len(mission.reference))
        min_depth = np.min(mission.cave_depth)
        max_height = np.max(mission.cave_height)

        plt.fill_between(x_values, mission.cave_height, mission.cave_depth, color='blue', alpha=0.3)
        plt.fill_between(x_values, mission.cave_depth, min_depth*np.ones(len(x_values)), 
                         color='saddlebrown', alpha=0.3)
        plt.fill_between(x_values, max_height*np.ones(len(x_values)), mission.cave_height, 
                         color='saddlebrown', alpha=0.3)
        plt.plot(self.position[:, 0], self.position[:, 1], label='Trajectory')
        plt.plot(mission.reference, 'r', linestyle='--', label='Reference')
        plt.legend(loc='upper right')
        plt.show()

@dataclass
class Mission:
    reference: np.ndarray
    cave_height: np.ndarray
    cave_depth: np.ndarray

    @classmethod
    def random_mission(cls, duration: int, scale: float):
        (reference, cave_height, cave_depth) = generate_reference_and_limits(duration, scale)
        return cls(reference, cave_height, cave_depth)

    @classmethod
    def from_csv(cls, file_name: str):
        import pandas as pd
        from pathlib import Path
        import os

        tried = []

        # Start with the raw path as provided
        p = Path(file_name)
        tried.append(str(p))

        # If absolute and exists, use it
        if p.is_absolute() and p.exists():
            chosen = p
        else:
            chosen = None

            # 1) Path relative to current working directory (what Jupyter uses when running the notebook)
            cwd_candidate = Path(os.getcwd()) / file_name
            tried.append(str(cwd_candidate))
            if cwd_candidate.exists():
                chosen = cwd_candidate

            # 2) Try to find repo root by searching upwards from cwd for a 'uuv_mission' folder
            if chosen is None:
                psearch = Path(os.getcwd())
                repo_root_found = None
                for _ in range(20):
                    if (psearch / 'uuv_mission').exists():
                        repo_root_found = psearch
                        break
                    if psearch.parent == psearch:
                        break
                    psearch = psearch.parent
                if repo_root_found is not None:
                    candidate = repo_root_found / file_name
                    tried.append(str(candidate))
                    if candidate.exists():
                        chosen = candidate
                    else:
                        candidate2 = repo_root_found / 'data' / Path(file_name).name
                        tried.append(str(candidate2))
                        if candidate2.exists():
                            chosen = candidate2

            # 3) Fallback to module-based repo root (this file's parent parent)
            if chosen is None:
                try:
                    module_repo_root = Path(__file__).resolve().parents[1]
                    candidate = module_repo_root / file_name
                    tried.append(str(candidate))
                    if candidate.exists():
                        chosen = candidate
                    else:
                        candidate2 = module_repo_root / 'data' / Path(file_name).name
                        tried.append(str(candidate2))
                        if candidate2.exists():
                            chosen = candidate2
                except Exception:
                    # if __file__ isn't available for some reason, ignore
                    pass

        if chosen is None or not Path(chosen).exists():
            raise FileNotFoundError(
                f"Mission CSV not found. Tried the following paths:\n" + "\n".join(tried)
            )

        df = pd.read_csv(chosen)

        # Expect columns 'reference', 'cave_height', 'cave_depth'
        if not {'reference', 'cave_height', 'cave_depth'}.issubset(df.columns):
            raise ValueError("CSV must contain 'reference', 'cave_height' and 'cave_depth' columns")

        reference = df['reference'].to_numpy()
        cave_height = df['cave_height'].to_numpy()
        cave_depth = df['cave_depth'].to_numpy()

        return cls(reference, cave_height, cave_depth)


class ClosedLoop:
    def __init__(self, plant: Submarine, controller):
        self.plant = plant
        self.controller = controller

    def simulate(self,  mission: Mission, disturbances: np.ndarray) -> Trajectory:

        T = len(mission.reference)
        if len(disturbances) < T:
            raise ValueError("Disturbances must be at least as long as mission duration")
        
        positions = np.zeros((T, 2))
        actions = np.zeros(T)
        self.plant.reset_state()

        # If the controller has a reset method, call it
        if hasattr(self.controller, 'reset'):
            try:
                self.controller.reset()
            except Exception:
                pass

        for t in range(T):
            positions[t] = self.plant.get_position()
            observation_t = self.plant.get_depth()

            # Compute control action using the provided controller interface.
            # Controller may implement a `compute(reference, observation)` method
            if hasattr(self.controller, 'compute'):
                actions[t] = float(self.controller.compute(mission.reference[t], observation_t))
            else:
                # If controller is a callable, call it directly with (reference, observation)
                actions[t] = float(self.controller(mission.reference[t], observation_t))

            # Apply action and disturbance to the plant
            self.plant.transition(actions[t], disturbances[t])

        return Trajectory(positions)
        
    def simulate_with_random_disturbances(self, mission: Mission, variance: float = 0.5) -> Trajectory:
        disturbances = np.random.normal(0, variance, len(mission.reference))
        return self.simulate(mission, disturbances)
