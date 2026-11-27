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

SEED = 0                 # fixed seed used for the figure runs
MC_SEEDS = range(30)     # seeds used for the results table
K_STEPS = 5000
USK = np.array([[0.5, 0.03]]).T
CASES = [(K_STEPS + 1, "No compass"), (1, "Compass every step"), (100, "Compass every 100 steps")]
COLORS = ["tab:blue", "tab:orange", "tab:green"]

# The lab plots are only needed for the live animation, so they are skipped here.
plt.pause = lambda *args: None
DifferentialDriveSimulatedRobot.PlotRobot = lambda self: None
EKF_3DOFDifferentialDriveInputDisplacement.PlotState = lambda self: None


def run(period, seed):
    """Runs the Part I filter. The compass noise comes from its own random stream,
    so the true trajectory and the encoder readings are the same in the three cases."""
    np.random.seed(seed)
    compass_rng = np.random.default_rng(seed + 1000)

    def read_compass(robot):
        return robot.xsk[2, 0] + compass_rng.normal(0.0, robot.v_yaw_std), robot.v_yaw_std ** 2

    plt.close("all")
    robot = DifferentialDriveSimulatedRobot(np.zeros((6, 1)), [])
    robot.ReadCompass = read_compass.__get__(robot)
    robot.yaw_reading_frequency = period
    ekf = EKF_3DOFDifferentialDriveInputDisplacement(K_STEPS, robot)
    robot.visualizationInterval = K_STEPS + 1
    ekf.LocalizationLoop(np.zeros((3, 1)), np.zeros((3, 3)), USK)
    error = ekf.log_xs[0:3] - ekf.log_x
    error[2] = (error[2] + np.pi) % (2 * np.pi) - np.pi
    return ekf, error


def metrics(ekf, error):
    sigma = ekf.log_sigma
    inside = np.mean(np.abs(error[:, 1:]) <= 3 * sigma[:, 1:]) * 100
    return [np.sqrt(np.mean(error[0] ** 2 + error[1] ** 2)),
            np.rad2deg(np.sqrt(np.mean(error[2] ** 2))),
            sigma[0, -1], sigma[1, -1], np.rad2deg(sigma[2, -1]), inside]


# Figure runs
runs = [run(period, SEED) for period, _ in CASES]
t = np.arange(K_STEPS) * 0.1

fig, ax = plt.subplots(figsize=(5.2, 5.2))
ax.plot(runs[0][0].log_xs[0], runs[0][0].log_xs[1], "k--", lw=1.5, label="True trajectory")
for (ekf, _), (_, name), c in zip(runs, CASES, COLORS):
    ax.plot(ekf.log_x[0], ekf.log_x[1], color=c, lw=1, label=name)
ax.set_xlabel("x [m]")
ax.set_ylabel("y [m]")
ax.axis("equal")
ax.grid(alpha=0.3)
ax.legend(fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "part1_trajectories.png"), dpi=200)

labels = ["$x$ error [m]", "$y$ error [m]", r"$\psi$ error [deg]"]
fig, axs = plt.subplots(3, 3, figsize=(10, 6.5), sharex=True)
for col, ((ekf, error), (_, name), c) in enumerate(zip(runs, CASES, COLORS)):
    for row in range(3):
        scale = np.rad2deg(1) if row == 2 else 1
        ax = axs[row, col]
        ax.plot(t, error[row] * scale, color=c, lw=0.8)
        ax.plot(t, 3 * ekf.log_sigma[row] * scale, "k", lw=0.8)
        ax.plot(t, -3 * ekf.log_sigma[row] * scale, "k", lw=0.8)
        ax.grid(alpha=0.3)
        if col == 0:
            ax.set_ylabel(labels[row])
    axs[0, col].set_title(name, fontsize=10)
    axs[2, col].set_xlabel("time [s]")
axs[0, 0].set_ylim(-30, 30)
axs[1, 0].set_ylim(-30, 30)
axs[2, 0].set_ylim(-60, 60)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "part1_errors.png"), dpi=200)

# Results table: mean over several seeds
print("case | pos RMSE [m] | yaw RMSE [deg] | final sx [m] | final sy [m] | final syaw [deg] | inside 3 sigma [%]")
for period, name in CASES:
    m = np.mean([metrics(*run(period, s)) for s in MC_SEEDS], axis=0)
    print(f"{name} | " + " | ".join(f"{v:.2f}" for v in m))
