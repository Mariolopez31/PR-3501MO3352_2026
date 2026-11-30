from GFLocalization import *
from EKF import *
from DR_3DOFDifferentialDrive import *
from DifferentialDriveSimulatedRobot import *

class EKF_3DOFDifferentialDriveCtVelocity(GFLocalization, DR_3DOFDifferentialDrive, EKF):

    def __init__(self, kSteps, robot, *args):

        self.x0 = np.zeros((6, 1))  # estimated state: [x, y, yaw, u, v, r]^T
        self.P0 = np.zeros((6, 6))  # initial covariance

        # this is required for plotting
        self.index = [IndexStruct("x", 0, None), IndexStruct("y", 1, None), IndexStruct("yaw", 2, 1),
                 IndexStruct("u", 3, 2), IndexStruct("v", 4, 3), IndexStruct("yaw_dot", 5, None)]

        super().__init__(self.index, kSteps, robot, self.x0, self.P0, *args)
        # Usa la geometría del mismo robot que genera los encoders.
        self.wheelRadius = robot.wheelRadius
        self.wheelBase = robot.wheelBase
        self.dt = robot.dt
        # Ruido de aceleración en ejes del robot (u, v, r), el mismo orden que el simulador.
        self.Qk_acc = np.diag(np.array([0.1 ** 2, 0.01 ** 2, np.deg2rad(1) ** 2]))
        self.sigma_v = 0.01  # desviación de la medida v = 0 (m/s)

    def f(self, xk_1, uk):
        # Velocidad constante: la pose avanza con la velocidad del estado y la velocidad se mantiene.
        eta, nu = Pose3D(xk_1[0:3]), xk_1[3:6]
        return np.vstack((eta.oplus(nu * self.dt), nu))

    def Jfx(self, xk_1):
        # [[J1+ , J2+ dt], [0, I]]: la pose depende de la pose y de la velocidad anteriores.
        eta, nu = Pose3D(xk_1[0:3]), xk_1[3:6]
        return np.block([[eta.J_1oplus(nu * self.dt), eta.J_2oplus() * self.dt],
                         [np.zeros((3, 3)), np.eye(3)]])

    def Jfw(self, xk_1):
        # La aceleración desplaza la pose 1/2 w dt^2 (girado al mundo) y cambia la velocidad w dt.
        eta = Pose3D(xk_1[0:3])
        return np.vstack((eta.J_2oplus() * 0.5 * self.dt ** 2, np.eye(3) * self.dt))

    def h(self, xk):  #:hm(self, xk):
        # Modelo lineal: selecciona las componentes medidas en este paso.
        return self.Hk @ xk

    def GetInput(self):
        """

        :return: uk,Qk:
        """
        # No hay entrada: los encoders pasan a ser una medida. Qk es el ruido de aceleración.
        return np.zeros((0, 1)), self.Qk_acc

    def GetMeasurements(self):  # override the observation model
        """

        :return: zk, Rk, Hk, Vk
        """
        # Encoders en cada paso: velocidad [u, v, r] a partir de los pulsos del último paso.
        # v = 0 porque las ruedas no deslizan de lado; se le da una varianza pequeña.
        zsk, Re = self.robot.ReadEncoders()
        k = 2 * np.pi * self.wheelRadius / self.robot.pulse_x_wheelTurns
        w = self.wheelBase
        J_vel = k / self.dt * np.array([[0.5, 0.5],
                                        [0.0, 0.0],
                                        [-1 / w, 1 / w]])
        zk = J_vel @ zsk
        Rk = J_vel @ Re @ J_vel.T + np.diag([0.0, self.sigma_v ** 2, 0.0])
        Hk = np.hstack((np.zeros((3, 3)), np.eye(3)))
        # Compás cada yaw_reading_frequency pasos.
        if self.robot.k % self.robot.yaw_reading_frequency == 0:
            yaw, variance = self.robot.ReadCompass()
            expected_yaw = self.xk_bar[2, 0]
            yaw = expected_yaw + (yaw - expected_yaw + np.pi) % (2 * np.pi) - np.pi
            zk = np.vstack((np.array([[yaw]]), zk))
            Rk = np.block([[np.array([[variance]]), np.zeros((1, 3))],
                           [np.zeros((3, 1)), Rk]])
            Hk = np.vstack((np.array([[0.0, 0.0, 1.0, 0.0, 0.0, 0.0]]), Hk))
        self.Hk = Hk
        Vk = np.eye(zk.shape[0])
        return zk, Rk, Hk, Vk


if __name__ == '__main__':
    kSteps = 5000
    # Simulación y estimación: [x, y, yaw, u, v, r].
    robot = DifferentialDriveSimulatedRobot(np.zeros((6, 1)), [])
    robot.yaw_reading_frequency = 1  # Cambiar a 100 o kSteps + 1 para comparar.

    x0 = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]).T
    P0 = np.diag(np.array([0.0, 0.0, 0.0, 0.5 ** 2, 0 ** 2, 0.05 ** 2]))

    dd_robot = EKF_3DOFDifferentialDriveCtVelocity(kSteps, robot)  # initialize robot and KF
    dd_robot.LocalizationLoop(x0, P0, np.array([[0.5, 0.03]]).T)  # run localization loop
