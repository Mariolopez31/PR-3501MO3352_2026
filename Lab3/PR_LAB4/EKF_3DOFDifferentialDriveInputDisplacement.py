from GFLocalization import *
from EKF import *
from DR_3DOFDifferentialDrive import *
from DifferentialDriveSimulatedRobot import *

class EKF_3DOFDifferentialDriveInputDisplacement(GFLocalization, DR_3DOFDifferentialDrive, EKF):
    """
    This class implements an EKF localization filter for a 3 DOF Diffenteial Drive using an input displacement motion model incorporating
    yaw measurements from the compass sensor.
    It inherits from :class:`GFLocalization.GFLocalization` to implement a localization filter, from the :class:`DR_3DOFDifferentialDrive.DR_3DOFDifferentialDrive` class and, finally, it inherits from
    :class:`EKF.EKF` to use the EKF Gaussian filter implementation for the localization.
    """
    def __init__(self, kSteps, robot, *args):
        """
        Constructor. Creates the list of  :class:`IndexStruct.IndexStruct` instances which is required for the automated plotting of the results.
        Then it defines the inital stawe vecto mean and covariance matrix and initializes the ancestor classes.

        :param kSteps: number of iterations of the localization loop
        :param robot: simulated robot object
        :param args: arguments to be passed to the base class constructor
        """

        self.dt = 0.1  # dt is the sampling time at which we iterate the KF
        x0 = np.zeros((3, 1))  # estimated state: [x, y, yaw]^T
        P0 = np.zeros((3, 3))  # initial covariance

        # this is required for plotting
        index = [IndexStruct("x", 0, None), IndexStruct("y", 1, None), IndexStruct("yaw", 2, 0)]

        self.t_1 = 0
        self.t = 0
        self.Dt = self.t - self.t_1
        super().__init__(index, kSteps, robot, x0, P0, *args)
        # Usa la geometría del mismo robot que genera los encoders.
        self.wheelRadius = robot.wheelRadius
        self.wheelBase = robot.wheelBase
        self.dt = robot.dt

    def f(self, xk_1, uk):
        # La pose anterior se compone con el desplazamiento medido.
        return Pose3D(xk_1).oplus(uk)

    def Jfx(self, xk_1):
        # Derivada respecto a la pose anterior; usa el desplazamiento guardado en Prediction.
        return Pose3D(xk_1).J_1oplus(self.uk)

    def Jfw(self, xk_1):
        # El ruido se suma al desplazamiento; J_2oplus lo gira a ejes del mundo.
        return Pose3D(xk_1).J_2oplus()

    def h(self, xk):
        # La brújula observa solo la orientación.
        return xk[2:3, :]

    def GetInput(self):
        zsk, Re = self.robot.ReadEncoders()  # pulsos [nL, nR] y su covarianza
        k = 2 * np.pi * self.wheelRadius / self.robot.pulse_x_wheelTurns  # metros por pulso
        w = self.wheelBase
        # Conversión lineal pulsos -> desplazamiento [d, 0, dpsi] en ejes del robot.
        J_enc = k * np.array([[0.5, 0.5],
                              [0.0, 0.0],
                              [-1 / w, 1 / w]])
        uk = J_enc @ zsk
        Qk = J_enc @ Re @ J_enc.T  # covarianza del desplazamiento
        return uk, Qk

    def GetMeasurements(self):
        # El contador del robot ya se ha incrementado en fs(); el primer paso es k=1.
        if self.robot.k % self.robot.yaw_reading_frequency != 0:
            return None, None, None, None
        yaw, variance = self.robot.ReadCompass()
        # Escoge el ángulo equivalente más cercano a la predicción.
        # Así Update puede restar normalmente incluso al cruzar +/-pi.
        expected_yaw = self.xk_bar[2, 0]
        yaw = expected_yaw + (yaw - expected_yaw + np.pi) % (2 * np.pi) - np.pi
        zk = np.array([[yaw]])
        Rk = np.array([[variance]])
        Hk = np.array([[0.0, 0.0, 1.0]])
        Vk = np.ones((1, 1))
        return zk, Rk, Hk, Vk


if __name__ == '__main__':
    kSteps = 5000
    # Simulación: [x, y, yaw, u, v, r]. Estimación: solo [x, y, yaw].
    robot = DifferentialDriveSimulatedRobot(np.zeros((6, 1)), [])
    robot.yaw_reading_frequency = 1  # Cambiar a 100 o kSteps + 1 para comparar.
    x0 = np.zeros((3, 1))
    P0 = np.zeros((3, 3))
    dd_robot = EKF_3DOFDifferentialDriveInputDisplacement(kSteps, robot)
    dd_robot.LocalizationLoop(x0, P0, np.array([[0.5, 0.03]]).T)
