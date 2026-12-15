"""Independent LIBERO environment using OrcaGym for control and stepping."""

import json
from pathlib import Path
from uuid import uuid4

import numpy as np

from orca_gym.adapters.robosuite.controllers.osc import OperationalSpaceController
from stage2.physics import HostCameras, OrcaPhysics
from stage3.frames import SampleStamp, validate_frames
from stage3.goals import GoalPredicates


CAMERAS = ("agentview", "robot0_eye_in_hand")


class PandaOSC(OperationalSpaceController):
    def update(self, force=False):
        # Match the reference controller's extra forward pass before a state refresh.
        if self.new_update or force:
            self.gym.mj_forward()
        super().update(force=force)


class CandidateEnv:
    action_dim = 7

    def __init__(self, folder, demo=None, camera_size=128, backend="mujoco", *,
                 world_factory=OrcaPhysics, camera_factory=HostCameras, controller_factory=PandaOSC):
        self.folder = Path(folder)
        self.metadata = json.loads((self.folder / "task.json").read_text())
        self.xml = self.folder / ("scene.xml" if demo is None else f"demo_{demo}.xml")
        self.demo = demo
        self.backend = backend
        self.camera_size = camera_size
        self.world_factory = world_factory
        self.camera_factory = camera_factory
        self.controller_factory = controller_factory
        self.reset_generation = 0
        self.frame_sequence = 0
        self.physics = None
        self.renderer = None
        with np.load(self.folder / "initial.npz", allow_pickle=False) as bundle:
            self.initial = dict(bundle)
        self.reset_index = 0
        try:
            self.configure_physics(0)
        except Exception:
            self.close()
            raise

    def configure_physics(self, trial):
        fixtures = None
        if self.backend == "euler" and self.demo is None:
            fixtures = (self.initial["body_pos"][trial], self.initial["body_quat"][trial])
        self.physics = self.world_factory(self.xml, self.backend, fixtures)
        self.world_id = uuid4().hex
        self.world_trial = trial
        self.physics.validate_joint_layout(self.metadata, self.folder.name)
        self.predicates = GoalPredicates(self.physics, self.metadata)
        self.arm_joints = self.metadata["arm_joints"]
        self.finger_joints = self.metadata["finger_joints"]
        self.arm_actuators = self.metadata["arm_actuators"]
        self.finger_actuators = self.metadata["finger_actuators"]
        self.arm_limits = self.physics.actuator_limits(self.arm_actuators).T
        self.finger_limits = self.physics.actuator_limits(self.finger_actuators)
        self.control_steps = round(0.05 / self.physics.timestep)
        self.renderer = self.camera_factory(self.physics, self.camera_size) if self.camera_size else None

    @property
    def model(self):
        """Compatibility view for existing MuJoCo diagnostic tools."""
        return self.physics.model

    @property
    def data(self):
        return self.physics.data

    def reset(self, trial=None):
        trial = self.reset_index if trial is None else trial
        self.reset_index = trial + 1
        if self.backend == "euler" and self.demo is None and trial != self.world_trial:
            self.close()
            try:
                self.configure_physics(trial)
            except Exception:
                self.close()
                raise
        self.physics.reset()
        self.reset_generation += 1
        self.gripper = np.zeros(2)
        if self.demo is None:
            if self.backend == "mujoco":
                self.physics.set_fixture_poses(self.initial["body_pos"][trial], self.initial["body_quat"][trial])
            self.physics.set_site_colors(self.initial["rgba"][trial])
            self.restore(self.initial["reset"][trial])
        else:
            self.physics.set_joint_positions(self.arm_joints, self.initial["nullspace"][trial])
        names = self.metadata["arm_joints"]
        config = dict(self.metadata["controller"])
        config.update(sim=self.physics, eef_name=self.metadata["eef_site"],
                      joint_indexes=self.physics.controller_joint_indexes(names),
                      actuator_range=self.arm_limits)
        self.controller = self.controller_factory(**config)
        self.sample_time = 0.0
        self.sampled = False
        self.sample(force=True)
        return self.observation

    def restore(self, state):
        self.physics.restore(state)

    def set_init_state(self, state):
        self.restore(state)
        self.predicates.update_visualization(self.metadata["show_sites"])
        self.sample(force=True)
        return self.observation

    def get_sim_state(self):
        return self.physics.snapshot()

    def observe(self):
        pos, _ = self.physics.site_pose(self.metadata["eef_site"])
        quat = self.physics.body_quaternion(self.metadata["eef_body"])[[1, 2, 3, 0]]
        obs = dict(robot0_eef_pos=pos.copy(), robot0_eef_quat=quat,
                   robot0_gripper_qpos=self.physics.positions(self.finger_joints),
                   robot0_gripper_qvel=self.physics.velocities(self.finger_joints),
                   robot0_joint_pos=self.physics.positions(self.arm_joints),
                   robot0_joint_vel=self.physics.velocities(self.arm_joints))
        self.frame_sequence += 1
        self.sample_stamp = SampleStamp(self.world_id, self.reset_generation, self.physics.steps,
                                        self.frame_sequence, self.physics.time)
        if self.renderer:
            frames = self.renderer.capture(CAMERAS, self.sample_stamp)
            try:
                obs.update(validate_frames(frames, CAMERAS, self.sample_stamp, self.camera_size))
            except ValueError as exc:
                raise ValueError(f"{self.folder.name} at {self.sample_stamp}: {exc}") from exc
        return obs

    def sample(self, force=False):
        # LIBERO's robosuite observables sample after a physics substep.
        self.sample_time += self.physics.timestep
        if force or not self.sampled:
            self.observation = self.observe()
            self.sampled = True
        if self.sample_time >= 0.05:
            self.sample_time %= 0.05
            self.sampled = False

    def step(self, action):
        action = np.asarray(action)
        if action.shape != (7,) or not np.isfinite(action).all():
            raise ValueError("Expected a finite seven-dimensional Panda action")
        for index in range(self.control_steps):
            self.physics.mj_forward()
            if index == 0:
                self.controller.set_goal(action[:6])
            torque = self.controller.run_controller()
            self.physics.set_actuators(self.arm_actuators, np.clip(torque, *self.arm_limits))
            self.gripper = np.clip(self.gripper + np.array([-1, 1]) *
                                   self.metadata["gripper_speed"] * np.sign(action[6]), -1, 1)
            self.physics.set_actuators(self.finger_actuators, (
                (self.finger_limits[:, 1] + self.finger_limits[:, 0]) * 0.5
                + (self.finger_limits[:, 1] - self.finger_limits[:, 0]) * 0.5 * self.gripper
            ))
            self.physics.advance()
            self.sample()
        values = [self.predicates.evaluate(goal) for goal in self.metadata["goals"]]
        success = all(values)
        self.predicates.update_visualization(self.metadata["show_sites"])
        info = dict(predicates=values, sample_substep=self.sample_stamp.substep,
                    predicate_substep=self.physics.steps)
        return self.observation, float(success), success, info

    def close(self):
        try:
            if self.renderer:
                self.renderer.close()
        finally:
            self.renderer = None
            if self.physics:
                self.physics.close()
                self.physics = None
