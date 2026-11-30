import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.join(HERE, "..", "PR_LAB4")
FIG = os.path.join(HERE, "figures")
sys.path.insert(0, LAB)
os.makedirs(FIG, exist_ok=True)
os.chdir(LAB)  # VehicleIcon loads 'DifferentialDrive.png' from the cwd

from DifferentialDriveSimulatedRobot import DifferentialDriveSimulatedRobot  # noqa: E402
from EKF_3DOFDifferentialDriveInputDisplacement import EKF_3DOFDifferentialDriveInputDisplacement  # noqa: E402
from EKF_3DOFDifferentialDriveCtVelocity import EKF_3DOFDifferentialDriveCtVelocity  # noqa: E402

SEED = 0                 # fixed seed used for the figure runs
K_STEPS = 5000
USK = np.array([[0.5, 0.03]]).T
CASES = [(K_STEPS + 1, "No compass"), (1, "Compass every step"), (100, "Compass every 100 steps")]
# Filters, initial state/covariance, figure prefix and PlotState size (one row per state).
MODELS = [
    (EKF_3DOFDifferentialDriveInputDisplacement, np.zeros((3, 1)), np.zeros((3, 3)), "part1", (13, 6)),
    (EKF_3DOFDifferentialDriveCtVelocity, np.zeros((6, 1)),
     np.diag([0.0, 0.0, 0.0, 0.5 ** 2, 0.0, 0.05 ** 2]), "part1ct", (13, 10)),
]

# The given plots (live animation and PlotState) are drawn by the lab code itself.
plt.pause = lambda *args: None
PLOT_ROBOT = DifferentialDriveSimulatedRobot.PlotRobot


def run(model, x0, P0, period, seed):
    """Runs one filter. The compass noise comes from its own random stream,
    so the true trajectory and the encoder readings are the same in the three cases."""
    np.random.seed(seed)
    compass_rng = np.random.default_rng(seed + 1000)

    def read_compass(robot):
        return robot.xsk[2, 0] + compass_rng.normal(0.0, robot.v_yaw_std), robot.v_yaw_std ** 2

    plt.close("all")
    robot = DifferentialDriveSimulatedRobot(np.zeros((6, 1)), [])
    robot.ReadCompass = read_compass.__get__(robot)
    robot.yaw_reading_frequency = period
    ekf = model(K_STEPS, robot)
    ekf.LocalizationLoop(x0, P0, USK)
    return ekf


# Figures from the given plotting code, one run per compass period (seed 0):
# the last frame of the live animation and the PlotState figure.
plt.rcParams["font.size"] = 13
for model, x0, P0, prefix, state_size in MODELS:
    frames = []
    for i, (period, _) in enumerate(CASES, start=1):
        ekf = run(model, x0, P0, period, SEED)
        state_fig = plt.gcf()  # created by PlotState at the end of LocalizationLoop
        state_fig.set_size_inches(*state_size)
        state_fig.tight_layout()
        state_fig.savefig(os.path.join(FIG, f"{prefix}_plotstate_{i}.png"), dpi=200)
        vfig = ekf.robot.vehicleFig
        vfig.set_size_inches(5, 5)
        vfig.axes[0].set_title("")
        vfig.canvas.draw()
        frames.append(np.asarray(vfig.canvas.buffer_rgba()))
    plt.close("all")
    fig, axs = plt.subplots(1, 3, figsize=(15, 5))
    for ax, frame, (period, _) in zip(axs, frames, CASES):
        ax.imshow(frame)
        ax.set_title(f"yaw_reading_frequency = {period}", fontsize=12, family="monospace")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"{prefix}_trajectories.png"), dpi=200, bbox_inches="tight")
