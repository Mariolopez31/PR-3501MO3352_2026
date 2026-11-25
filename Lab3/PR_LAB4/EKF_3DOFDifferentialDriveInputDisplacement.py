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
        # TODO: Ok, falta revisar si codigo mejorable menos chat pero cuadra
        metres_per_pulse = 2 * np.pi * self.wheelRadius / self.robot.pulse_x_wheelTurns
        d_left, d_right = (uk * metres_per_pulse).flatten()
        distance = (d_left + d_right) / 2
        turn = (d_right - d_left) / self.wheelBase
        displacement = Pose3D(np.array([[distance], [0.0], [turn]]))
        return Pose3D(xk_1).oplus(displacement)

    def Jfx(self, xk_1):
        # TODO: REVISAR. p55??
        # Sensibilidad de la predicción frente a la pose anterior.
        scale = 2 * np.pi * self.wheelRadius / self.robot.pulse_x_wheelTurns
        distance = scale * (self.uk[0, 0] + self.uk[1, 0]) / 2
        turn = scale * (self.uk[1, 0] - self.uk[0, 0]) / self.wheelBase
        displacement = Pose3D(np.array([[distance], [0.0], [turn]]))
        return Pose3D(xk_1).J_1oplus(displacement)

    def Jfw(self, xk_1):
        # Regla de la cadena: pulsos -> desplazamiento local -> pose global.
        # J_2oplus es 3x3; la conversión es 3x2. Wk será 3x2 porque Qk es 2x2.
        scale = 2 * np.pi * self.wheelRadius / self.robot.pulse_x_wheelTurns
        encoder_to_displacement = scale * np.array([
            [0.5, 0.5],
            [0.0, 0.0],
            [-1 / self.wheelBase, 1 / self.wheelBase]
        ])
        return Pose3D(xk_1).J_2oplus() @ encoder_to_displacement

    def h(self, xk):
        # La brújula observa solo la orientación.
        return xk[2:3, :]

    def GetInput(self):
        # Qk es la covarianza del ruido de los pulsos izquierdo y derecho.
        return self.robot.ReadEncoders()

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
