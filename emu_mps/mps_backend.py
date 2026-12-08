from pulser.backend import EmulatorBackend, Results, BitStrings
from emu_mps.mps_config import MPSConfig
from emu_base import init_logging, PulserData, SequenceData
from emu_mps.mps_backend_impl import create_impl, MPSBackendImpl
import pickle
import os
import time
import pathlib


class MPSBackend(EmulatorBackend):
    """
    A backend for emulating Pulser sequences using Matrix Product States (MPS),
    aka tensor trains.

    Args:
        sequence: The sequence to be executed.
        config (MPSConfig): Configuration for the MPS backend.
        mimic_qpu: Whether to enforce Register constrains imposed
            by the device in the Sequence.
    """

    default_config = MPSConfig(observables=[BitStrings(evaluation_times=[1.0])])

    @staticmethod
    def resume(autosave_file: str | pathlib.Path) -> Results:
        """
        Resume simulation from autosave file.
        Only resume simulations from data you trust!
        Unpickling of untrusted data is not safe.
        """
        if isinstance(autosave_file, str):
            autosave_file = pathlib.Path(autosave_file)

        if not autosave_file.is_file():
            raise ValueError(f"Not a file: {autosave_file}")

        with open(autosave_file, "rb") as f:
            impl: MPSBackendImpl = pickle.load(f)

        impl.autosave_file = autosave_file
        impl.last_save_time = time.time()
        logger = init_logging(impl.config.log_level, impl.config.log_file)

        logger.warning(
            f"Resuming simulation from file {autosave_file}\n"
            f"Saving simulation state every {impl.config.autosave_dt} seconds"
        )

        return MPSBackend._run(impl)

    def run(self) -> Results:
        """
        Emulates the given sequence.

        Returns:
            the simulation results
        """
        assert isinstance(self._config, MPSConfig)

        pulser_data = PulserData(
            sequence=self._sequence, config=self._config, dt=self._config.dt
        )
        results = []
        for sequence_data in pulser_data.get_sequences():
            results.append(self._run_from_sequence_data(sequence_data, self._config))
        return Results.aggregate(results)

    @staticmethod
    def _run_from_sequence_data(
        sequence_data: SequenceData, config: MPSConfig
    ) -> Results:
        impl = create_impl(sequence_data, config)
        impl.init()  # This is separate from the constructor for testing purposes.
        return MPSBackend._run(impl)

    @staticmethod
    def _run(impl: MPSBackendImpl) -> Results:
        while not impl.is_finished():
            impl.progress()

        results = impl.permute_results(impl.results, impl.config.optimize_qubit_ordering)

        if impl.autosave_file.is_file():
            os.remove(impl.autosave_file)

        return results
