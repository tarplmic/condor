from abc import ABC, abstractmethod
from enum import Enum

import numpy as np


class BaseCallback(ABC):
    """
    Base abstract class for all other condor solver failure callbacks
    to inherit from.
    """

    @abstractmethod
    def __call__(self, solver_class):
        """
        All solver failure callbacks must have solver_class passed in as an input
        to allow for different arguments depending on the callback.
        """
        pass


class TrajAnalysisPrintDebugCallback(BaseCallback):
    """
    Callback specific to TrajectoryAnalysis models. This computes a time
    history of outputs, state derivatives, and states for the model up
    until the solver failure. It also prints out this data for the final
    time step before failure.
    """

    def compute_states_outputs_derivs(self, system):
        traj_analysis = self.model_instance.implementation
        self.traj_analysis = traj_analysis

        res = system.result

        # system.result doesn't save off dynamic_ouptuts by default,
        # so generate them here
        output_hist = np.empty(
            (np.array(res.t).size, traj_analysis.model.dynamic_output._count)
        )
        # create history of state derivatives
        dot_hist = np.empty(np.array(res.x).shape)
        if traj_analysis.dynamic_output_func:
            for idx, (t, x) in enumerate(zip(res.t, res.x)):
                output_hist[idx, None] = traj_analysis.dynamic_output_func(
                    res.p, t, x
                ).T
                dot_hist[idx, None] = system.dots(res.t[idx], np.array(res.x)[idx, :])

        res.y = output_hist

        # convert to np arrays for bind_result function
        res.x = np.array(res.x)
        res.y = np.array(res.y)

        self.traj_analysis.bind_result(traj_analysis.model_instance, res)
        self.dot_hist = self.traj_analysis.model.state.wrap(dot_hist.T)

    def __call__(self, solver_class):
        system = solver_class.system

        self.compute_states_outputs_derivs(system)
        traj_analysis = self.traj_analysis

        print("\n\nSimulation Time Before Failure: ")
        print(system.result.t[-1])

        print("\n\nValues of States Before Failure: ")
        for name in traj_analysis.model_instance.state.asdict():
            data = traj_analysis.model_instance.state.asdict()[name]
            print(f"\nValue of {name} before integration failure:")
            print(data[..., -1])

        print("\n\nValues of State Derivatives Before Failure: ")
        for name in traj_analysis.model_instance.state.asdict():
            data = self.dot_hist.asdict()[name]
            print(f"\nValue of {name} derivative before integration failure:")
            print(data[..., -1])

        print("\n\nValues of Outputs Before Failure: ")
        for name in traj_analysis.model_instance.dynamic_output.asdict():
            data = traj_analysis.model_instance.dynamic_output.asdict()[name]
            print(f"\nValue of {name} before integration failure:")
            print(data[..., -1])


class TrajAnalysisSaveNpzCallback(BaseCallback):
    """
    Callback specific to TrajectoryAnalysis models. This saves time
    history data to a npz file.
    """

    def __init__(self, path="trajectory_analysis_result_log"):
        self.debug_file_name = path

    def __call__(self, solver_class):
        print(f"Saving results to {self.debug_file_name}")
        system = solver_class.system
        system.result.save(self.debug_file_name)


class BreakpointCallback(BaseCallback):
    """
    General callback to call a breakpoint upon solver failure.
    """

    def __call__(self, solver_class):
        breakpoint()


class ThrowExceptionCallback(BaseCallback):
    """
    General callback to call an exception upon solver failure.
    """

    def __call__(self, solver_class):
        error_msg = "Integration unsuccessful"
        raise RuntimeError(error_msg)


class SolverCallbackEnum(Enum):
    """
    This is the enum that maps user input strings to one of the default
    callback classes.
    """

    Base = BaseCallback
    TrajAnalysisPrintDebug = TrajAnalysisPrintDebugCallback
    TrajAnalysisSaveNpz = TrajAnalysisSaveNpzCallback
    Breakpoint = BreakpointCallback
    ThrowException = ThrowExceptionCallback


def create_solver_failure_callback(model_instance, failure_callback_choices):
    if failure_callback_choices is not None:
        stacked_callbacks = []

        if not isinstance(failure_callback_choices, list):
            failure_callback_choices = [failure_callback_choices]

        for handle in failure_callback_choices:
            if isinstance(handle, str):
                # This handle string has to be member of SolverCallbackEnum
                try:
                    callback_class = SolverCallbackEnum[handle].value
                except KeyError as e:
                    error_msg = (
                        "solver_failure_callback Option in "
                        f"{model_instance.__class__.__name__} recieved a value"
                        f" of '{handle}'. This is not a valid member of "
                        "SolverCallbackEnum. Make sure you are using CamelCase."
                    )
                    raise KeyError(error_msg) from e

                callback = callback_class()
                callback.model_instance = model_instance
                stacked_callbacks.append(callback)

            elif callable(handle):
                handle.model_instance = model_instance
                stacked_callbacks.append(handle)

        def stacked_callable(solver_class):
            for func in stacked_callbacks:
                func(solver_class)

        callback = stacked_callable
    else:
        callback = None

    return callback
