import pickle

from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataclasses import AgentInput, Trajectory, Scene, SensorConfig


class LoadTrajectoryAgent(AbstractAgent):
    """Scores a pre-computed trajectory prediction pickle (token -> poses)."""

    requires_scene = True

    def __init__(
        self,
        trajectory_sampling: TrajectorySampling = TrajectorySampling(time_horizon=4, interval_length=0.5),
        pred_traj_path: str = None,
    ):
        """
        :param trajectory_sampling: trajectory sampling specification
        :param pred_traj_path: path to a pickle mapping token(str) -> poses ndarray (num_poses, 3)
        """
        super().__init__(trajectory_sampling=trajectory_sampling, requires_scene=True)
        self._trajectory_sampling = trajectory_sampling
        with open(pred_traj_path, "rb") as file:
            self._pred_dict = pickle.load(file)

    def name(self) -> str:
        """Inherited, see superclass."""
        return self.__class__.__name__

    def initialize(self) -> None:
        """Inherited, see superclass."""
        pass

    def get_sensor_config(self) -> SensorConfig:
        """Inherited, see superclass."""
        return SensorConfig.build_no_sensors()

    def compute_trajectory(self, agent_input: AgentInput, scene: Scene) -> Trajectory:
        """
        Returns the stored predicted trajectory for the scene's current token.
        :param agent_input: Dataclass with agent inputs.
        :param scene: Scene dataclass (needed to resolve the current token).
        :return: Trajectory with the pre-computed poses.
        """
        token = scene.frames[scene.scene_metadata.num_history_frames - 1].token

        assert token in self._pred_dict, f"Token {token} not found in prediction dictionary."
        poses = self._pred_dict[token]
        return Trajectory(poses)
