import math
import os
import pathlib
import pickle
import random
import time
import typing
import uuid
import logging

from copy import deepcopy
from collections import Counter
from enum import Enum, auto
from types import MethodType
from typing import Any, Optional

import torch
from pulser.backend import EmulationConfig, Observable, Results, State, AggregationMethod
from pulser.exceptions.serialization import AbstractReprError

from emu_base import (
    DEVICE_COUNT,
    SequenceData,
    get_max_rss_cpu,
    get_max_rss_gpu,
    HamiltonianType,
    is_evaluation_time,
)
from emu_base.math.brents_root_finding import BrentsRootFinder
from emu_base.utils import deallocate_tensor

from emu_mps.hamiltonian import make_H, update_H
from emu_mps.mpo import MPO
from emu_mps.mps import MPS
from emu_mps.mps_config import MPSConfig
from emu_base.jump_lindblad_operators import compute_noise_from_lindbladians
import emu_mps.optimatrix as optimat
from emu_mps.solver import Solver
from emu_mps.solver_utils import (
    evolve_pair,
    evolve_single,
    minimize_energy_pair,
    new_right_bath,
    right_baths,
)
from emu_mps.utils import (
    extended_mpo_factors,
    extended_mps_factors,
    get_extended_site_index,
    new_left_bath,
)
from emu_mps.cuda_semantics import (
    fetch_bath_from_cpu,
    offload_bath_to_cpu,
    synchronize_transfers,
    wait_for_transfers,
)

dtype = torch.complex128


class Statistics(Observable):
    def __init__(
        self,
        evaluation_times: typing.Sequence[float] | None,
        data: list[float],
        timestep_count: int,
    ):
        super().__init__(
            evaluation_times=evaluation_times,
            default_aggregation_method=AggregationMethod.SKIP,
        )
        self.data = data
        self.timestep_count = timestep_count

    @property
    def _base_tag(self) -> str:
        return "statistics"

    def __call__(
        self,
        config: EmulationConfig,
        t: float,
        state: State,
        hamiltonian: typing.Any,
        result: Results,
    ) -> None:
        """
        Store the statistics at time t. Statistics are taken at every time step, so
        unlike `Observable.__call__`, this does not look t up in the evaluation
        times, which would take O(number of steps) at each step.
        """
        value = self.apply(config=config, state=state, hamiltonian=hamiltonian)
        result._store(observable=self, time=t, value=value)

    def apply(
        self,
        *,
        config: EmulationConfig,
        state: State,
        **kwargs: Any,
    ) -> dict:
        """Calculates the observable to store in the Results."""
        assert isinstance(state, MPS)
        duration = self.data[-1]
        if state.factors[0].is_cuda:
            max_mem_cpu = get_max_rss_cpu()
            max_mem_gpu = get_max_rss_gpu()

            logging.getLogger("emulators").info(
                f"step = {len(self.data)}/{self.timestep_count}, "
                + f"χ = {state.get_max_bond_dim()}, "
                + f"|ψ| = {state.get_memory_footprint():.3f} MB, "
                + f"RSS_CPU = {max_mem_cpu:.3f} MB, "
                + f"RSS = {max_mem_gpu:.3f} MB, "
                + f"Δt = {duration:.3f} s"
            )

            return {
                "max_bond_dimension": state.get_max_bond_dim(),
                "memory_footprint": state.get_memory_footprint(),
                "RSS_cpu": max_mem_cpu,
                "RSS": max_mem_gpu,
                "duration": duration,
            }
        else:
            max_mem = get_max_rss_cpu()

            logging.getLogger("emulators").info(
                f"step = {len(self.data)}/{self.timestep_count}, "
                + f"χ = {state.get_max_bond_dim()}, "
                + f"|ψ| = {state.get_memory_footprint():.3f} MB, "
                + f"RSS = {max_mem:.3f} MB, "
                + f"Δt = {duration:.3f} s"
            )

            return {
                "max_bond_dimension": state.get_max_bond_dim(),
                "memory_footprint": state.get_memory_footprint(),
                "RSS": max_mem,
                "duration": duration,
            }


class SwipeDirection(Enum):
    LEFT_TO_RIGHT = auto()
    RIGHT_TO_LEFT = auto()


class MPSBackendImpl:
    current_time: float = (
        0.0  # While dt is an integer, noisy collapse can happen at non-integer times.
    )

    well_prepared_qubits_filter: Optional[torch.Tensor]
    hamiltonian: MPO
    state: MPS
    left_baths: list[torch.Tensor]
    right_baths: list[torch.Tensor]
    target_time: float
    results: Results
    _swipe_direction: SwipeDirection = SwipeDirection.LEFT_TO_RIGHT
    _sweep_index: int = 0
    _timestep_index: int = 0

    def __init__(self, mps_config: MPSConfig, pulser_data: SequenceData):
        self.config = mps_config
        self.target_times = pulser_data.target_times
        self.target_time = self.target_times[1]
        self.pulser_data = pulser_data
        self.qubit_count = pulser_data.qubit_count
        assert self.qubit_count >= 2, (
            "emu_mps is designed for more than 2 qubits. "
            "Consider using the emu_sv backend."
        )

        self.has_lindblad_noise = len(pulser_data.lindblad_ops) > 0
        self.eigenstates = pulser_data.eigenstates
        self.dim = pulser_data.dim
        self.lindblad_noise = torch.zeros(self.dim, self.dim, dtype=dtype)

        self.qubit_permutation = (
            optimat.minimize_bandwidth(
                # The dominant interaction term should be first
                pulser_data.interaction_matrix(self.target_times[-1])[0]
            )
            if self.config.optimize_qubit_ordering
            else optimat.eye_permutation(self.qubit_count)
        )

        # The initial state is reordered through its amplitudes, which only exist
        # for a state created with from_state_amplitudes() and not modified since.
        self._initial_state_repr: dict[str, Any] | None = None
        initial_state = self.config.initial_state
        if initial_state is not None and not torch.equal(
            self.qubit_permutation, optimat.eye_permutation(self.qubit_count)
        ):
            try:
                self._initial_state_repr = initial_state._to_abstract_repr()
            except AbstractReprError:
                logging.getLogger("emulators").warning(
                    "emu-mps can only reorder an initial state created with"
                    " `from_state_amplitudes()` and not modified afterwards;"
                    " using `optimize_qubit_ordering = False` instead."
                )
                self.qubit_permutation = optimat.eye_permutation(self.qubit_count)

        self.omega = pulser_data.omega[:, self.qubit_permutation]
        self.delta = pulser_data.delta[:, self.qubit_permutation]
        self.phi = pulser_data.phi[:, self.qubit_permutation]
        self.timestep_count: int = self.omega.shape[0]

        # move to emu-base when emu-sv supports non-rydberg?
        interaction_ops: torch.Tensor
        if pulser_data.hamiltonian_type == HamiltonianType.Rydberg:
            interaction_ops = torch.tensor(
                [[[0.0, 0.0], [0.0, 1.0]]], dtype=torch.complex128
            )
        elif pulser_data.hamiltonian_type == HamiltonianType.XY:
            interaction_ops = 2**0.5 * torch.tensor(
                [
                    [[0.0, 0.5], [0.5, 0.0]],
                    [[0.0, -0.5j], [0.5j, 0.0]],
                    [[2**-0.5, 0.0], [0.0, 0.0]],
                ],
                dtype=torch.complex128,
            )
        else:
            raise ValueError(
                f"Hamiltonian type {pulser_data.hamiltonian_type} is unknown."
            )

        self.interaction_ops = interaction_ops
        self.hamiltonian_type = pulser_data.hamiltonian_type
        self.time = time.time()

        self.results = Results(
            atom_order=optimat.permute_tuple(
                pulser_data.qubit_ids, self.qubit_permutation
            ),
            total_duration=int(self.target_times[-1]),
        )
        self.statistics = Statistics(
            evaluation_times=None,
            data=[],
            timestep_count=self.timestep_count,
        )
        self.autosave_file = self._get_autosave_filepath(self.config.autosave_prefix)
        logging.getLogger("emulators").debug(
            f"""Will save simulation state to file "{self.autosave_file.name}"
            every {self.config.autosave_dt} seconds.\n"""
            f"""To resume: `MPSBackend().resume("{self.autosave_file}")`"""
        )
        self.last_save_time = time.time()

        requested_gpu = (
            self.config.gpu if self.config.gpu is not None else DEVICE_COUNT > 0
        )
        if requested_gpu and DEVICE_COUNT == 0:
            logging.getLogger("emulators").warning(
                "Requested to run on GPU but none is available, running on CPU"
            )
        self.use_gpu: bool = requested_gpu and DEVICE_COUNT > 0

    def _get_interaction_matrix(self) -> torch.Tensor:
        """Get the interaction matrix for the current time step, applying qubit
        permutation and dark qubit filtering if necessary."""
        matrix = self.pulser_data.interaction_matrix(
            0.5 * (self.current_time + self.target_time)
        )

        # permutation if optimization is enabled
        if not torch.equal(
            self.qubit_permutation, optimat.eye_permutation(self.qubit_count)
        ):
            matrix = optimat.permute_tensor(matrix, self.qubit_permutation)

        if self.well_prepared_qubits_filter is not None:
            matrix = matrix[:, self.well_prepared_qubits_filter, :][
                :, :, self.well_prepared_qubits_filter
            ]

        if self.pulser_data.hamiltonian_type == HamiltonianType.XY:
            # duplicate the XY interaction, because the XX and YY term
            # are treated separately in make_H
            matrix = torch.stack((matrix[0], matrix[0], matrix[1]))
        return matrix

    def __getstate__(self) -> dict:
        # Offloaded bath tensors are read on the CPU when pickling;
        # any pending transfers into them must be finished.
        synchronize_transfers()
        d = self.__dict__.copy()
        options = deepcopy(self.config._backend_options)
        cp = type(self.config)(**options)  # BackendConfig does not deepcopy directly
        d["config"] = cp
        d["state"].config = cp
        for obs in cp.observables:
            obs.apply = MethodType(type(obs).apply, obs)  # type: ignore[method-assign]
        # mypy thinks the method below is an attribute, because of the __getattr__ override
        d["results"] = self.results._to_abstract_repr()  # type: ignore[operator]
        return d

    def __setstate__(self, d: dict) -> None:
        self.__dict__ = d
        self.results = Results._from_abstract_repr(d["results"])  # type: ignore [attr-defined]
        self.config.monkeypatch_observables()
        if self.use_gpu:
            self.left_baths = [x.pin_memory() if x.is_cpu else x for x in self.left_baths]
            self.right_baths = [
                x.pin_memory() if x.is_cpu else x for x in self.right_baths
            ]

    @staticmethod
    def _get_autosave_filepath(autosave_prefix: str) -> pathlib.Path:
        return pathlib.Path(os.getcwd()) / (
            autosave_prefix + str(uuid.uuid1(clock_seq=1337)) + ".dat"
        )

    def init_dark_qubits(self) -> None:
        # has_state_preparation_error
        if self.pulser_data.state_prep_error > 0.0:
            bad_atoms = self.pulser_data.bad_atoms
            self.well_prepared_qubits_filter = torch.logical_not(torch.tensor(bad_atoms))
        else:
            self.well_prepared_qubits_filter = None
        logging.getLogger("emulators").debug(
            f"Init dark qubits filter: {self.well_prepared_qubits_filter}"
        )

        if self.well_prepared_qubits_filter is not None:
            # if we permute qubits, then the filter should be permuted too
            self.well_prepared_qubits_filter = optimat.permute_tensor(
                self.well_prepared_qubits_filter, self.qubit_permutation
            )
            self.qubit_count = sum(1 for x in self.well_prepared_qubits_filter if x)
            self.omega = self.omega[:, self.well_prepared_qubits_filter]
            self.delta = self.delta[:, self.well_prepared_qubits_filter]
            self.phi = self.phi[:, self.well_prepared_qubits_filter]

    def init_initial_state(self, initial_state: State | None = None) -> None:
        if initial_state is None:
            self.state = MPS.make(
                self.qubit_count,
                precision=self.config.precision,
                max_bond_dim=self.config.max_bond_dim,
                gpu=self.use_gpu,
                eigenstates=self.eigenstates,
            )
            return

        if self.well_prepared_qubits_filter is not None:
            raise NotImplementedError(
                "Specifying the initial state in the presence "
                "of state preparation errors is currently not implemented."
            )

        assert isinstance(initial_state, MPS)
        if not torch.equal(
            self.qubit_permutation, optimat.eye_permutation(self.qubit_count)
        ):
            # permute the initial state to match with permuted Hamiltonian
            # computed in __init__ for the initial state of the config
            abstr_repr = self._initial_state_repr
            self._initial_state_repr = None
            if abstr_repr is None or initial_state is not self.config.initial_state:
                abstr_repr = initial_state._to_abstract_repr()
            eigs = abstr_repr["eigenstates"]
            ampl = {
                optimat.permute_string(bstr, self.qubit_permutation): amp
                for bstr, amp in abstr_repr["amplitudes"].items()
            }
            initial_state = MPS.from_state_amplitudes(eigenstates=eigs, amplitudes=ampl)

        initial_state = MPS(
            # Deep copy of every tensor of the initial state.
            [f.detach().clone() for f in initial_state.factors],
            precision=self.config.precision,
            max_bond_dim=self.config.max_bond_dim,
            gpu=self.use_gpu,
            eigenstates=initial_state.eigenstates,
        )
        initial_state.truncate()
        initial_state *= 1 / initial_state.norm()
        self.state = initial_state
        self.state.orthogonalize(0)

    def init_noiseless_hamiltonian(self) -> None:
        """
        Must be called AFTER init_dark_qubits otherwise,
        too many factors are put in the Hamiltonian
        """
        self.current_interaction_matrix = self._get_interaction_matrix()
        self.hamiltonian = make_H(
            interaction_matrix=self.current_interaction_matrix,
            interaction_ops=self.interaction_ops,
            gpu=self.use_gpu,
            dim=self.dim,
        )
        self.update_H_no_noise()

    def update_H(self) -> None:
        update_H(
            hamiltonian=self.hamiltonian,
            omega=self.omega[self._timestep_index, :],
            delta=self.delta[self._timestep_index, :],
            phi=self.phi[self._timestep_index, :],
            noise=self.lindblad_noise,
        )

    def update_H_no_noise(self) -> None:
        update_H(
            hamiltonian=self.hamiltonian,
            omega=self.omega[self._timestep_index, :],
            delta=self.delta[self._timestep_index, :],
            phi=self.phi[self._timestep_index, :],
            noise=torch.zeros(self.dim, self.dim, dtype=dtype),  # no noise
        )

    def init_baths(self) -> None:
        self.left_baths = [
            torch.ones(1, 1, 1, dtype=dtype, device=self.state.factors[0].device)
        ]
        # clean up the memory in right baths, since otherwise we temporarily have
        # both the old and the new in memory, which can cause OOM errors
        self.right_baths: list[torch.Tensor] = []
        # Only the last bath of each stack is used at any given time (see _evolve);
        # the other ones are kept in CPU memory to reduce GPU memory pressure.
        self.right_baths = right_baths(
            self.state, self.hamiltonian, final_qubit=2, keep_inactive_on_cpu=True
        )
        assert len(self.right_baths) == self.qubit_count - 1

    def get_current_right_bath(self) -> torch.Tensor:
        return self.right_baths[-1]

    def get_current_left_bath(self) -> torch.Tensor:
        return self.left_baths[-1]

    def init(self) -> None:
        self.init_dark_qubits()
        self.init_initial_state(self.config.initial_state)
        self.init_noiseless_hamiltonian()
        self.fill_results()  # at t == 0 for pulser compatibility
        self.update_H()
        self.init_baths()

    def is_finished(self) -> bool:
        return self._timestep_index >= self.timestep_count

    def _evolve(
        self, *indices: int, dt: float, orth_center_right: Optional[bool] = None
    ) -> None:
        """
        Time-evolve the state's tensors located at the given 1 or 2 indices by dt,
        using the last baths stored in self.left_baths and self.right_baths.
        When 2 indices are given, they need to be consecutive.
        Updates the state's orthogonality center according to orth_center_right.

        The last bath of each stack must reside on the compute device; if it was
        prefetched with fetch_bath_from_cpu, the caller is responsible for calling
        wait_for_transfers() beforehand. No wait is done here, since that would
        also serialize against prefetches issued for later steps.
        """
        assert 1 <= len(indices) <= 2

        baths = (self.get_current_left_bath(), self.get_current_right_bath())

        if len(indices) == 1:
            assert orth_center_right is None
            (index,) = indices
            assert self.state.orthogonality_center == index

            self.state.factors[index] = evolve_single(
                state_factor=self.state.factors[index],
                ham_factor=self.hamiltonian.factors[index],
                baths=baths,
                dt=dt,
                config=self.config,
                is_hermitian=not self.has_lindblad_noise,
            )
        else:
            assert orth_center_right is not None
            l, r = indices
            assert r == l + 1, "Indices need to be consecutive"
            assert self.state.orthogonality_center in {l, r}, (
                "State needs to be orthogonalized" " on one of the evolved indices"
            )

            self.state.factors[l : r + 1] = evolve_pair(
                state_factors=self.state.factors[l : r + 1],
                ham_factors=self.hamiltonian.factors[l : r + 1],
                baths=baths,
                dt=dt,
                config=self.config,
                orth_center_right=orth_center_right,
                is_hermitian=not self.has_lindblad_noise,
                dim=self.dim,
            )

            self.state.orthogonality_center = r if orth_center_right else l

    def progress(self) -> None:
        """
        Do one unit of simulation work given the current state.
        Update the state accordingly.
        The state of the simulation is stored in self._sweep_index and
        self._swipe_direction.
        """
        if self.is_finished():
            return

        delta_time = self.target_time - self.current_time

        assert self.qubit_count >= 1
        if 1 <= self.qubit_count <= 2:
            # Corner case: only 1 or 2 qubits
            assert self._swipe_direction is SwipeDirection.LEFT_TO_RIGHT
            assert self._sweep_index == 0

            if self.qubit_count == 1:
                self._evolve(0, dt=delta_time)
            else:
                self._evolve(0, 1, dt=delta_time, orth_center_right=False)

            self.sweep_complete()
            self.save_simulation()
            return

        if self._swipe_direction is SwipeDirection.LEFT_TO_RIGHT:
            self._left_to_right_update_tdvp(delta_time=delta_time)
        else:
            self._right_to_left_update_tdvp(delta_time=delta_time)

        self.save_simulation()

    def _left_to_right_update_tdvp(self, delta_time: float) -> None:
        # Left-to-right swipe of TDVP
        # The right bath used below was prefetched by the previous step.
        wait_for_transfers()
        if self._sweep_index < self.qubit_count - 2:
            self._evolve(
                self._sweep_index,
                self._sweep_index + 1,
                dt=delta_time / 2,
                orth_center_right=True,
            )
            # Prefetch the right bath for the next step; the transfer overlaps
            # with the bath computation and the evolve_single below.
            self.right_baths[-2] = fetch_bath_from_cpu(
                self.right_baths[-2], self.right_baths[-1].device
            )
            self.left_baths.append(
                new_left_bath(
                    self.get_current_left_bath(),
                    self.state.factors[self._sweep_index],
                    self.hamiltonian.factors[self._sweep_index],
                )
            )
            # The previous left bath is unused until the right-to-left sweep
            # returns here; keep it in CPU memory in the meantime.
            self.left_baths[-2] = offload_bath_to_cpu(self.left_baths[-2])
            self._evolve(self._sweep_index + 1, dt=-delta_time / 2)
            self.right_baths.pop()
            self._sweep_index += 1
        else:
            # Time-evolution of the rightmost 2 tensors
            self._evolve(
                self._sweep_index,
                self._sweep_index + 1,
                dt=delta_time,
                orth_center_right=False,
            )
            self._swipe_direction = SwipeDirection.RIGHT_TO_LEFT

    def _right_to_left_update_tdvp(self, delta_time: float) -> None:
        if self._sweep_index > 0:
            # Prefetch the left bath used by the evolve_pair below; the transfer
            # overlaps with the bath computation and the evolve_single.
            self.left_baths[-2] = fetch_bath_from_cpu(
                self.left_baths[-2], self.left_baths[-1].device
            )
            self.right_baths.append(
                new_right_bath(
                    self.get_current_right_bath(),
                    self.state.factors[self._sweep_index + 1],
                    self.hamiltonian.factors[self._sweep_index + 1],
                )
            )
            if not self.has_lindblad_noise:
                # Free memory because it won't be used anymore
                deallocate_tensor(self.right_baths[-2])
            else:
                # With noise, the accumulated right baths are reused by the next
                # left-to-right sweep (quantum jump time finding); keep them in
                # CPU memory until then.
                self.right_baths[-2] = offload_bath_to_cpu(self.right_baths[-2])
            self._evolve(self._sweep_index, dt=-delta_time / 2)
            self.left_baths.pop()
            wait_for_transfers()  # for the left bath prefetched above
            self._evolve(
                self._sweep_index - 1,
                self._sweep_index,
                dt=delta_time / 2,
                orth_center_right=False,
            )
            self._sweep_index -= 1

        if self._sweep_index == 0:
            self.sweep_complete()
            self._swipe_direction = SwipeDirection.LEFT_TO_RIGHT

    def sweep_complete(self) -> None:
        self.current_time = self.target_time
        self.timestep_complete()

    def timestep_complete(self) -> None:
        self.fill_results()
        self._timestep_index += 1

        if not self.is_finished():
            self.target_time = self.target_times[self._timestep_index + 1]
            interaction_matrix = self._get_interaction_matrix()  # at new time

            is_the_same_matrix = torch.allclose(
                self.current_interaction_matrix,
                interaction_matrix,
                atol=1e-10,
            )
            if not is_the_same_matrix:
                self.current_interaction_matrix = interaction_matrix
                self.hamiltonian = make_H(
                    interaction_matrix=self.current_interaction_matrix,
                    interaction_ops=self.interaction_ops,
                    dim=self.dim,
                    gpu=self.use_gpu,
                )
            self.update_H()
            self.init_baths()

        self.statistics.data.append(time.time() - self.time)
        self.statistics(
            self.config,
            self.current_time / self.target_times[-1],
            self.state,
            self.hamiltonian,
            self.results,
        )
        self.time = time.time()

    def save_simulation(self) -> None:
        if self.last_save_time > time.time() - self.config.autosave_dt:
            return

        basename = self.autosave_file
        with open(basename.with_suffix(".new"), "wb") as file_handle:
            pickle.dump(self, file_handle)
        if basename.is_file():
            os.rename(basename, basename.with_suffix(".bak"))

        os.rename(basename.with_suffix(".new"), basename)
        autosave_filesize = os.path.getsize(self.autosave_file) / 1e6

        if basename.with_suffix(".bak").is_file():
            os.remove(basename.with_suffix(".bak"))

        self.last_save_time = time.time()

        logging.getLogger("emulators").debug(
            f"Saved simulation state in file {self.autosave_file} ({autosave_filesize}MB)"
        )

    def fill_results(self) -> None:
        normalized_state = 1 / self.state.norm() * self.state

        fractional_time = self.current_time / self.target_times[-1]

        callbacks_for_current_time_step = [
            callback
            for callback in self.config.observables
            if is_evaluation_time(self.config, callback, fractional_time)
        ]
        if not callbacks_for_current_time_step:
            return

        if self.well_prepared_qubits_filter is None:
            state = normalized_state
            hamiltonian = self.hamiltonian
        else:
            # Only do this potentially expensive step once and when needed.
            full_mpo = MPO(
                extended_mpo_factors(
                    self.hamiltonian.factors, self.well_prepared_qubits_filter
                )
            )
            full_state = MPS(
                extended_mps_factors(
                    normalized_state.factors,
                    self.well_prepared_qubits_filter,
                ),
                orthogonality_center=get_extended_site_index(
                    self.well_prepared_qubits_filter,
                    normalized_state.orthogonality_center,
                ),
                eigenstates=normalized_state.eigenstates,
            )
            state = full_state
            hamiltonian = full_mpo

        for callback in callbacks_for_current_time_step:
            callback(
                self.config,
                fractional_time,
                state,
                hamiltonian,
                self.results,
            )

    def permute_results(self, results: Results, permute: bool) -> Results:
        if permute:
            inv_perm = optimat.inv_permutation(self.qubit_permutation)
            permute_bitstrings(results, inv_perm)
            permute_occupations_and_correlations(results, inv_perm)
            permute_atom_order(results, inv_perm)
        return results


def permute_bitstrings(results: Results, perm: torch.Tensor) -> None:
    if "bitstrings" not in results.get_result_tags():
        return
    uuid_bs = results._find_uuid("bitstrings")

    results._results[uuid_bs] = [
        Counter({optimat.permute_string(bstr, perm): c for bstr, c in bs_counter.items()})
        for bs_counter in results._results[uuid_bs]
    ]


def permute_occupations_and_correlations(results: Results, perm: torch.Tensor) -> None:
    for corr in ["occupation", "correlation_matrix"]:
        if corr not in results.get_result_tags():
            continue

        uuid_corr = results._find_uuid(corr)
        corrs = results._results[uuid_corr]
        results._results[uuid_corr] = (
            [  # vector quantities become lists after results are serialized (e.g. for checkpoints)
                optimat.permute_tensor(
                    corr if isinstance(corr, torch.Tensor) else torch.tensor(corr), perm
                )
                for corr in corrs
            ]
        )


def permute_atom_order(results: Results, perm: torch.Tensor) -> None:
    at_ord = list(results.atom_order)
    at_ord = optimat.permute_list(at_ord, perm)
    results.atom_order = tuple(at_ord)


class NoisyMPSBackendImpl(MPSBackendImpl):
    """
    Version of MPSBackendImpl with non-zero lindbladian noise.
    Implements the Monte-Carlo Wave Function jump method.
    """

    jump_threshold: float
    aggregated_lindblad_ops: torch.Tensor
    norm_gap_before_jump: float
    root_finder: Optional[BrentsRootFinder]

    def __init__(self, config: MPSConfig, pulser_data: SequenceData):
        super().__init__(config, pulser_data)
        self.lindblad_ops = pulser_data.lindblad_ops
        self.root_finder = None

        assert self.lindblad_ops

    def init_lindblad_noise(self) -> None:
        stacked = torch.stack(self.lindblad_ops)
        # The below is used for batch computation of noise collapse weights.
        self.aggregated_lindblad_ops = stacked.conj().transpose(1, 2) @ stacked

        self.lindblad_noise = compute_noise_from_lindbladians(self.lindblad_ops, self.dim)

    def set_jump_threshold(self, bound: float) -> None:
        self.jump_threshold = random.uniform(0.0, bound)
        self.norm_gap_before_jump = self.state.norm().item() ** 2 - self.jump_threshold

    def init(self) -> None:
        self.init_lindblad_noise()
        super().init()
        self.set_jump_threshold(1.0)

    def sweep_complete(self) -> None:
        previous_time = self.current_time
        self.current_time = self.target_time
        previous_norm_gap_before_jump = self.norm_gap_before_jump
        self.norm_gap_before_jump = self.state.norm().item() ** 2 - self.jump_threshold

        if self.root_finder is None:
            # No quantum jump location finding in progress
            if self.norm_gap_before_jump < 0:
                # Initiate quantum jump location finding
                # Jump occurs when norm_gap_before_jump ~ 0
                self.root_finder = BrentsRootFinder(
                    start=previous_time,
                    end=self.current_time,
                    f_start=previous_norm_gap_before_jump,
                    f_end=self.norm_gap_before_jump,
                    epsilon=1,
                )
                self.target_time = self.root_finder.get_next_abscissa()
            else:
                self.timestep_complete()

            return

        self.norm_gap_before_jump = self.state.norm().item() ** 2 - self.jump_threshold
        self.root_finder.provide_ordinate(self.current_time, self.norm_gap_before_jump)

        if self.root_finder.is_converged(tolerance=1):
            self.do_random_quantum_jump()
            self.target_time = self.target_times[self._timestep_index + 1]
            self.root_finder = None
        else:
            self.target_time = self.root_finder.get_next_abscissa()

    def do_random_quantum_jump(self) -> None:
        jump_operator_weights = self.state.expect_batch(self.aggregated_lindblad_ops).real
        jumped_qubit_index, jump_operator = random.choices(
            [
                (qubit, op)
                for qubit in range(self.state.num_sites)
                for op in self.lindblad_ops
            ],
            weights=jump_operator_weights.view(-1).tolist(),
        )[0]

        self.state.apply(jumped_qubit_index, jump_operator)
        self.state.orthogonalize(0)
        self.state *= 1 / self.state.norm()
        self.init_baths()

        norm_after_normalizing = self.state.norm().item()
        assert math.isclose(norm_after_normalizing, 1, abs_tol=1e-10)
        self.set_jump_threshold(norm_after_normalizing**2)

    def timestep_complete(self) -> None:
        self.update_H_no_noise()
        super().timestep_complete()


class DMRGBackendImpl(MPSBackendImpl):
    def __init__(
        self,
        mps_config: MPSConfig,
        pulser_data: SequenceData,
        energy_tolerance: float = 1e-5,
        max_sweeps: int = 2000,
    ):

        if pulser_data.has_stochastic_noise or pulser_data.lindblad_ops:
            raise NotImplementedError(
                "DMRG solver does not currently support noise types"
            )
        super().__init__(mps_config, pulser_data)
        self.previous_energy: Optional[float] = None
        self.current_energy: Optional[float] = None
        self.sweep_count: int = 0
        self.energy_tolerance: float = energy_tolerance
        self.max_sweeps: int = max_sweeps

    def convergence_check(self, energy_tolerance: float) -> bool:
        if self.previous_energy is None or self.current_energy is None:
            return False
        return abs(self.current_energy - self.previous_energy) < energy_tolerance

    def progress(self) -> None:
        if self.is_finished():
            return

        # perform one two-site energy minimization and update
        idx = self._sweep_index
        assert self._swipe_direction in (
            SwipeDirection.LEFT_TO_RIGHT,
            SwipeDirection.RIGHT_TO_LEFT,
        ), "Unknown Swipe direction"

        orth_center_right = self._swipe_direction == SwipeDirection.LEFT_TO_RIGHT
        # The baths used below might have been prefetched by the previous step.
        wait_for_transfers()
        new_L, new_R, energy = minimize_energy_pair(
            state_factors=self.state.factors[idx : idx + 2],
            ham_factors=self.hamiltonian.factors[idx : idx + 2],
            baths=(self.left_baths[-1], self.right_baths[-1]),
            orth_center_right=orth_center_right,
            config=self.config,
            residual_tolerance=self.config.precision,
        )
        self.state.factors[idx], self.state.factors[idx + 1] = new_L, new_R
        self.state.orthogonality_center = idx + 1 if orth_center_right else idx
        self.current_energy = energy

        # updating baths and orthogonality center
        if self._swipe_direction == SwipeDirection.LEFT_TO_RIGHT:
            self._left_to_right_update(idx)
        elif self._swipe_direction == SwipeDirection.RIGHT_TO_LEFT:
            self._right_to_left_update(idx)
        else:
            raise Exception("Did not expect this")

        self.save_simulation()

    def _left_to_right_update(self, idx: int) -> None:
        if idx < self.qubit_count - 2:
            # Prefetch the right bath for the next minimization; the transfer
            # overlaps with the bath computation below.
            self.right_baths[-2] = fetch_bath_from_cpu(
                self.right_baths[-2], self.right_baths[-1].device
            )
            self.left_baths.append(
                new_left_bath(
                    self.get_current_left_bath(),
                    self.state.factors[idx],
                    self.hamiltonian.factors[idx],
                )
            )
            # The previous left bath is unused until the right-to-left sweep
            # returns here; keep it in CPU memory in the meantime.
            self.left_baths[-2] = offload_bath_to_cpu(self.left_baths[-2])
            self.right_baths.pop()
            self._sweep_index += 1

        if self._sweep_index == self.qubit_count - 2:
            self._swipe_direction = SwipeDirection.RIGHT_TO_LEFT

    def _right_to_left_update(self, idx: int) -> None:
        if idx > 0:
            # Prefetch the left bath for the next minimization; the transfer
            # overlaps with the bath computation below.
            self.left_baths[-2] = fetch_bath_from_cpu(
                self.left_baths[-2], self.left_baths[-1].device
            )
            self.right_baths.append(
                new_right_bath(
                    self.get_current_right_bath(),
                    self.state.factors[idx + 1],
                    self.hamiltonian.factors[idx + 1],
                )
            )
            # The accumulated right baths are reused by the next left-to-right
            # sweep; keep them in CPU memory until then.
            self.right_baths[-2] = offload_bath_to_cpu(self.right_baths[-2])
            self.left_baths.pop()
            self._sweep_index -= 1

        if self._sweep_index == 0:
            self.state.orthogonalize(0)
            self._swipe_direction = SwipeDirection.LEFT_TO_RIGHT
            self.sweep_count += 1
            self.sweep_complete()

    def sweep_complete(self) -> None:
        # This marks the end of one full sweep: checking convergence
        if self.convergence_check(self.energy_tolerance):
            self.current_time = self.target_time
            self.timestep_complete()
        elif self.sweep_count + 1 > self.max_sweeps:
            # not converged
            raise RuntimeError(f"DMRG did not converge after {self.max_sweeps} sweeps")
        else:
            # not converged for the current sweep. restart
            self.previous_energy = self.current_energy

        assert self._sweep_index == 0
        assert self.state.orthogonality_center == 0
        assert self._swipe_direction == SwipeDirection.LEFT_TO_RIGHT
        self.current_energy = None


def create_impl(data: SequenceData, config: MPSConfig) -> MPSBackendImpl:

    if data.lindblad_ops:
        return NoisyMPSBackendImpl(config, data)
    if config.solver == Solver.DMRG:
        return DMRGBackendImpl(config, data)
    return MPSBackendImpl(config, data)
