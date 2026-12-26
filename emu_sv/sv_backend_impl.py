import time
import typing
import torch
import logging

from emu_sv.hamiltonians import (
    FusedRydbergHamiltonian,
    RydbergHamiltonian,
    RydbergLindbladian,
)

from pulser.backend import (
    Results,
    Observable,
    Occupation,
    State,
    EmulationConfig,
    AggregationMethod,
)
from emu_base import (
    SequenceData,
    get_max_rss_cpu,
    get_max_rss_gpu,
    is_evaluation_time,
)

from emu_base.utils import available_memory
from emu_sv.enums import Solver, Exponentiator
from emu_sv.state_vector import StateVector
from emu_sv.density_matrix_state import DensityMatrix
from emu_sv.dense_state import DenseState
from emu_sv.sv_config import SVConfig
from emu_sv.time_evolution import (
    EvolveStateVector,
    EvolveDensityMatrix,
    EvolveMonteCarlo,
    BaseStepper,
    Exponentiation,
    Lanczos,
    Chebyshev,
)
from emu_sv.time_evolution.steppers import (
    JUMP_TIME_TOLERANCE_FRACTION,
    EvolveMonteCarloBatch,
)

_TIME_CONVERSION_COEFF = 0.001  # Omega and delta are given in rad/μs, dt in ns


def _hamiltonian_type(
    device: torch.device, n: int
) -> type[FusedRydbergHamiltonian] | type[RydbergHamiltonian]:
    return (
        FusedRydbergHamiltonian
        if FusedRydbergHamiltonian.is_available(device, n)
        else RydbergHamiltonian
    )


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
        **kwargs: typing.Any,
    ) -> dict:
        """Calculates the observable to store in the Results."""
        assert isinstance(state, StateVector | DensityMatrix)
        assert isinstance(config, SVConfig)
        duration = self.data[-1]
        max_mem = get_max_rss_gpu() if state.data.is_cuda else get_max_rss_cpu()
        logging.getLogger("emulators").info(
            f"step = {len(self.data)}/{self.timestep_count}, "
            + f"RSS = {max_mem:.3f} MB, "
            + f"Δt = {duration:.3f} s"
        )

        return {
            "RSS": max_mem,
            "duration": duration,
        }


class SVBackendImpl:
    """
    This class is used to handle the state vector and density matrix evolution.

    The pulses and the interaction matrix are sampled at the midpoint of each time
    step, so the Hamiltonian is constant over a step. Consecutive steps with the
    same Hamiltonian, and no observable to evaluate in between, are fused into a
    single exponentiation (see `fused_intervals`): one large step is much cheaper
    than many small ones, for Chebyshev and Lanczos alike, as both need a number of
    operator applications that grows sublinearly with the step at small steps.
    """

    good_qubits: list[int] | None

    def __init__(self, config: SVConfig, data: SequenceData):
        self.pulser_lindblads = data.lindblad_ops
        use_density_matrix = bool(self.pulser_lindblads) and not (
            (config.solver == Solver.DEFAULT and data.has_stochastic_noise)
            or config.solver == Solver.MONTECARLO
        )
        state_type = DensityMatrix if use_density_matrix else StateVector

        self._config = config
        self._data = data
        self.target_times = data.target_times
        self.omega = data.omega
        self.delta = data.delta
        self.phi = data.phi
        self.nsteps = data.omega.shape[0]
        # in init_dark_qubits, omega will be truncated to exclude bad atoms
        self.nqubits = data.omega.shape[1]
        self.interaction_matrix = data.interaction_matrix

        if config.initial_state is not None:
            if data.state_prep_error > 0.0:
                raise NotImplementedError(
                    "Initial state and state preparation error can not be together."
                )
            if config.initial_state.n_qudits != self.nqubits:
                raise ValueError(
                    "Mismatch in number of atoms: initial state has "
                    f"{config.initial_state.n_qudits} and the sequence has {self.nqubits}"
                )

        requested_gpu = self._config.gpu
        if requested_gpu is None:
            requested_gpu = True

        self.resolved_gpu = requested_gpu

        self.use_density_matrix = use_density_matrix
        self.init_dark_qubits()
        self.init_initial_state(config, state_type)

        # the Hamiltonian is a RydbergLindbladian for density matrices, and for state
        # vectors a RydbergHamiltonian, applied by the fused kernel where it can be
        self.stepper = self.init_stepper(use_density_matrix)

        self.time = time.time()
        self.results = Results(
            atom_order=data.qubit_ids,
            total_duration=int(self.target_times[-1]),
        )
        self.statistics = Statistics(
            evaluation_times=None,
            data=[],
            timestep_count=self.nsteps,
        )
        self._current_H: None | RydbergLindbladian | RydbergHamiltonian = None

    @property
    def n_simulated(self) -> int:
        """The number of simulated qubits: all but the bad atoms."""
        return self.omega.shape[1]

    def init_initial_state(self, config: SVConfig, state_type: typing.Type) -> None:
        self.state: DensityMatrix | StateVector
        config_state = config.initial_state
        if config_state is not None:
            if type(config_state) is DenseState:
                if config_state.data.dim() == 1:
                    config_state = StateVector(
                        config_state.data, gpu=config_state.data.is_cuda
                    )
                else:
                    config_state = DensityMatrix(
                        config_state.data, gpu=config_state.data.is_cuda
                    )
            if state_type == DensityMatrix and type(config_state) is StateVector:
                config_state = DensityMatrix.from_state_vector(config_state)
            assert isinstance(config_state, state_type)
            self.state = state_type(config_state.data.clone(), gpu=self.resolved_gpu)
        else:
            self.state = state_type.make(self.n_simulated, gpu=self.resolved_gpu)

    def init_stepper(self, use_density_matrix: bool) -> BaseStepper:
        max_krylov_dim = self._config.max_krylov_dim
        hamiltonian_type = _hamiltonian_type(self.state.data.device, self.n_simulated)
        exponentiator = self.init_exponentiator(use_density_matrix)
        if use_density_matrix:
            return EvolveDensityMatrix(exponentiator, max_krylov_dim)
        if self.pulser_lindblads:
            return EvolveMonteCarlo(
                exponentiator,
                max_krylov_dim,
                hamiltonian_type,
                # jump times are located relative to the configured step, not to
                # the (possibly fused) step actually taken
                jump_time_tolerance=JUMP_TIME_TOLERANCE_FRACTION
                * self._config.dt
                * _TIME_CONVERSION_COEFF,
            )
        return EvolveStateVector(exponentiator, max_krylov_dim, hamiltonian_type)

    def init_exponentiator(self, use_density_matrix: bool) -> Exponentiation:
        """
        The exponentiator requested in the config. By default, Chebyshev if there's
        no Lindblad noise, and Lanczos otherwise. Chebyshev works on state vectors,
        with or without the non-Hermitian jump noise of the Monte Carlo stepper, but
        not on density matrices (the Lindbladian is not of the form H - iΓ).
        """
        requested = self._config.exponentiator
        if requested == Exponentiator.CHEBYSHEV and use_density_matrix:
            raise ValueError(
                "Exponentiator.CHEBYSHEV is not available for density-matrix "
                "evolution; use Exponentiator.LANCZOS."
            )
        if requested == Exponentiator.CHEBYSHEV or (
            requested == Exponentiator.DEFAULT and not use_density_matrix
        ):
            return Chebyshev()
        return Lanczos(self._config.max_krylov_dim)

    def init_dark_qubits(self) -> None:
        """
        Leave the bad atoms (state preparation errors) out of the simulated system:
        they stay in the ground state, with no drive, interaction or noise acting on
        them. Each bad atom halves the size of a state vector, and quarters that of a
        density matrix during the evolution.
        The observables get the state and Hamiltonian of all the atoms
        (see `_full_state_and_hamiltonian`).
        """
        if self._data.state_prep_error == 0.0 or not any(self._data.bad_atoms):
            self.good_qubits = None
            return
        good = [i for i, bad in enumerate(self._data.bad_atoms) if not bad]
        self.good_qubits = good

        self.omega = self.omega[:, good]
        self.delta = self.delta[:, good]
        self.phi = self.phi[:, good]

        original = self.interaction_matrix
        # The reduced matrix is built once per matrix object `original` returns
        # (it returns the same object as long as its content is the same), so
        # that this callable does too: `fused_intervals` relies on it.
        cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

        def interaction_matrix(t: float) -> torch.Tensor:
            mat = original(t)
            cached = cache.get(id(mat))
            if cached is not None and cached[0] is mat:
                return cached[1]
            reduced = mat[:, good][:, :, good]
            if len(cache) >= 4:  # bounded, in case `original` makes new tensors
                del cache[next(iter(cache))]
            cache[id(mat)] = (mat, reduced)  # keeping `mat` alive pins its id
            return reduced

        self.interaction_matrix = interaction_matrix

    def step(self, start: int, end: int) -> None:
        """One step of the evolution, from time index `start` to `end`"""
        dt = self.target_times[end] - self.target_times[start]
        self._evolve_step(dt, start, end)
        self._apply_observables(end)
        self._save_statistics(end)

    def _midpoint(self, start: int, end: int) -> float:
        return 0.5 * (self.target_times[start] + self.target_times[end])

    def _evolve_step(self, dt: float, start: int, end: int) -> None:
        """
        Evolve from time index `start` to `end` (`start` + 1 by default) with the
        Hamiltonian of step `start`: the pulses are sampled at the midpoint of each
        step and the interaction matrix is read at the midpoint of the interval,
        which `fused_intervals` guarantees is the same for every step in it.
        """
        self._current_H = None  # save a bit of memory
        if self.n_simulated == 0:
            return  # all atoms are bad: nothing evolves
        self.state.data, self._current_H = self.stepper.apply(
            dt * _TIME_CONVERSION_COEFF,
            self.omega[start],
            self.delta[start],
            self.phi[start],
            self.interaction_matrix(self._midpoint(start, end))[0],
            self.state.data,
            self._config.krylov_tolerance,
            self.pulser_lindblads,
        )

    def _callbacks_at(self, step_idx: int) -> list[Observable]:
        """The observables evaluated at time index `step_idx`."""
        norm_time = self.target_times[step_idx] / self.target_times[-1]
        return [
            callback
            for callback in self._config.observables
            if is_evaluation_time(self._config, callback, norm_time)
        ]

    def fused_intervals(self) -> list[tuple[int, int]]:
        """
        The time-index intervals (start, end) to evolve over in one exponentiation
        each, covering all steps in order. Consecutive steps are fused when their
        pulse parameters are equal, their interaction matrices are the same object
        (which the Pulser adapter guarantees when they are equal in content), and
        no observable is evaluated at the time between them. Nothing is fused when
        gradients are requested: the parameters of the two steps are then distinct
        inputs of the computation, which a fused step would not both differentiate.
        """
        nsteps = self.nsteps
        if nsteps == 0:
            return []
        if torch.is_grad_enabled() and any(
            t.requires_grad for t in (self.omega, self.delta, self.phi, self.state.data)
        ):
            return [(i, i + 1) for i in range(nsteps)]
        same_pulses = (
            (self.omega[1:] == self.omega[:-1]).all(dim=1)
            & (self.delta[1:] == self.delta[:-1]).all(dim=1)
            & (self.phi[1:] == self.phi[:-1]).all(dim=1)
        ).tolist()
        intervals = []
        start = 0
        previous = self.interaction_matrix(self._midpoint(0, 1))
        for i in range(1, nsteps):
            matrix = self.interaction_matrix(self._midpoint(i, i + 1))
            fuse = (
                same_pulses[i - 1]
                and matrix is previous
                and not (torch.is_grad_enabled() and matrix.requires_grad)
                and not self._callbacks_at(i)
            )
            if not fuse:
                intervals.append((start, i))
                start = i
                previous = matrix
        intervals.append((start, nsteps))
        return intervals

    def _apply_observables(
        self, step_idx: int, skip: typing.Container[Observable] = ()
    ) -> None:
        """Evaluate the observables due at `step_idx`, except those in `skip`."""
        norm_time = self.target_times[step_idx] / self.target_times[-1]
        callbacks_for_current_time_step = [
            c for c in self._callbacks_at(step_idx) if c not in skip
        ]
        if not callbacks_for_current_time_step:
            return
        norm = self.state.norm()
        state: DensityMatrix | StateVector
        if not torch.allclose(norm, torch.tensor(1.0, dtype=torch.float64)):
            state = (1 / norm.item()) * self.state
        else:
            state = self.state
        hamiltonian: RydbergLindbladian | RydbergHamiltonian
        if self.good_qubits is not None:
            state, hamiltonian = self._full_state_and_hamiltonian(state, step_idx)
        else:
            if not self._current_H:
                self._current_H = self.stepper.get_hamiltonian(
                    omegas=self.omega[0],
                    deltas=self.delta[0],
                    phis=self.phi[0],
                    pulser_lindblads=self.pulser_lindblads,
                    interaction_matrix=self.interaction_matrix(
                        self._midpoint(step_idx, step_idx + 1)
                    )[0],
                    device=state.data.device,
                )
            hamiltonian = self._current_H
        for callback in callbacks_for_current_time_step:
            callback(
                self._config,
                norm_time,
                state,
                hamiltonian,  # type: ignore[arg-type]
                self.results,
            )

    def _full_state_and_hamiltonian(
        self, state: DensityMatrix | StateVector, step_idx: int
    ) -> tuple[DensityMatrix | StateVector, RydbergLindbladian | RydbergHamiltonian]:
        """
        The state and Hamiltonian of all the atoms at time index `step_idx`, from those
        of the simulated ones (see `init_dark_qubits`): the bad atoms are in the ground
        state, with no drive or interaction. Both take O(size of the state) to build.
        """
        assert self.good_qubits is not None
        n_total, good = self.nqubits, self.good_qubits
        good_set = set(good)
        device = state.data.device

        # the simulated qubits in the axes of the full state, ground (0) for the others
        index = tuple(slice(None) if q in good_set else 0 for q in range(n_total))
        if isinstance(state, DensityMatrix):
            full = torch.zeros(
                (2**n_total, 2**n_total), dtype=state.data.dtype, device=device
            )
            full.view([2] * 2 * n_total)[index + index] = state.data.view(
                [2] * 2 * len(good)
            )
        else:
            full = torch.zeros(2**n_total, dtype=state.data.dtype, device=device)
            full.view([2] * n_total)[index] = state.data.view([2] * len(good))
        full_state = type(state)(full, gpu=full.is_cuda)

        # the Hamiltonian of the step that ends at `step_idx`, as the stepper gives it
        step = max(step_idx - 1, 0)
        reduced_matrix = self.interaction_matrix(self._midpoint(step, step + 1))[0]
        good_idx = torch.tensor(good, dtype=torch.long)

        def full_vector(reduced: torch.Tensor) -> torch.Tensor:
            vector = torch.zeros(n_total, dtype=reduced.dtype, device=reduced.device)
            vector[good_idx] = reduced
            return vector

        omegas = full_vector(self.omega[step])
        deltas = full_vector(self.delta[step])
        phis = full_vector(self.phi[step])
        matrix = torch.zeros(
            (n_total, n_total), dtype=reduced_matrix.dtype, device=reduced_matrix.device
        )
        matrix[good_idx[:, None], good_idx] = reduced_matrix

        hamiltonian: RydbergLindbladian | RydbergHamiltonian
        if self.use_density_matrix:
            hamiltonian = RydbergLindbladian(
                omegas=omegas,
                deltas=deltas,
                phis=phis,
                pulser_lindblads=self.pulser_lindblads,
                interaction_matrix=matrix,
                device=device,
            )
        else:
            # The bad atoms do not interact: the interaction part of the diagonal is
            # that of the simulated qubits, whatever the state of the bad atoms.
            diag = self.stepper.interaction_diagonal(reduced_matrix, device)
            shape = [2 if q in good_set else 1 for q in range(n_total)]
            hamiltonian_type = _hamiltonian_type(device, n_total)
            hamiltonian = hamiltonian_type(
                omegas=omegas,
                deltas=deltas,
                phis=phis,
                interaction_matrix=matrix,
                device=device,
                noise=None,
                interaction_diag=diag.view(shape).expand([2] * n_total).reshape(-1),
            )
        return full_state, hamiltonian

    def _save_statistics(self, step_idx: int) -> None:
        norm_time = self.target_times[step_idx] / self.target_times[-1]

        self.statistics.data.append(time.time() - self.time)
        self.statistics(
            self._config,
            norm_time,
            self.state,
            self._current_H,  # type: ignore[arg-type]
            self.results,
        )
        self.time = time.time()

    def _run(self) -> Results:
        self._apply_observables(0)  # at t == 0 for pulser compatibility
        intervals = self.fused_intervals()
        self.statistics.timestep_count = len(intervals)
        for start, end in intervals:
            self.step(start, end)

        return self.results


# State-sized tensors a row of a Monte Carlo batch holds at its peak (the block and its
# copies in the jump search, the Chebyshev recurrence): up to 11.5 measured at n = 14-16
# on CUDA (more at small n, where the memory does not matter), with a margin.
MC_BATCH_ROW_VECTORS = 13
# Monte Carlo trajectories run in batches up to this many simulated qubits. Batching saves
# the per-trajectory work (kernel launches, Python), which dominates small states; from
# about 20 qubits one trajectory alone fills a GPU, and one by one is faster (on an A100).
MC_BATCH_MAX_QUBITS = 18


def mc_batch_rows(requested: int, state: torch.Tensor) -> int:
    """
    The rows of a Monte Carlo batch, at most `requested`, that fit in the free memory
    of the GPU of `state` (a trajectory's state vector); not capped on the CPU. The
    memory torch's caching allocator holds unused (e.g. the previous batch's) is
    released first: `available_memory` counts it as free, but its fragments could not
    serve the new batch's large blocks.
    """
    if not state.is_cuda:
        return requested
    torch.cuda.empty_cache()
    free = available_memory(state.device)
    assert free is not None  # always known on CUDA
    row = MC_BATCH_ROW_VECTORS * state.numel() * state.element_size()
    return max(1, min(requested, free // row))


def run_monte_carlo_batch(impls: list[SVBackendImpl]) -> list[Results]:
    """
    Run the Monte Carlo trajectories of `impls` together, as the rows of one block of
    states (see `EvolveMonteCarloBatch`); each keeps its own observables and results.
    They must simulate the same number of qubits, but may have different bad atoms.
    Every row's Hamiltonian is constant within its fused intervals, so the block is
    evolved over the intervals between the ends of any of them.
    """
    first = impls[0]
    device = first.state.data.device

    def sample(impl: SVBackendImpl) -> tuple[int, ...]:
        """
        Trajectories of the same noisy sample share these objects (PulserData). Those
        of `impl` itself are its own when it has bad atoms (`init_dark_qubits`).
        """
        data = impl._data
        return tuple(map(id, (data.omega, data.delta, data.phi, data.interaction_matrix)))

    samples = {sample(impl): impl for impl in impls}  # one trajectory of each sample

    def per_sample(start: int, end: int) -> dict[tuple[int, ...], tuple[typing.Any, ...]]:
        """
        The interaction matrix, its diagonal and the Hamiltonian of each sample, for
        the step from `start` to `end` (as `SVBackendImpl._evolve_step`): built once
        per sample, not per trajectory.
        """
        midpoint = first._midpoint(start, end)
        out = {}
        for key, impl in samples.items():
            matrix = impl.interaction_matrix(midpoint)[0]
            diag = impl.stepper.interaction_diagonal(matrix, device)
            ham = typing.cast(EvolveMonteCarlo, impl.stepper).get_hamiltonian(
                omegas=impl.omega[start],
                deltas=impl.delta[start],
                phis=impl.phi[start],
                pulser_lindblads=impl.pulser_lindblads,
                interaction_matrix=matrix,
                device=device,
                interaction_diag=diag,
            )
            out[key] = (matrix, diag, ham)
        return out

    ends = sorted({end for i in samples.values() for _, end in i.fused_intervals()})
    intervals = list(zip([0] + ends[:-1], ends))

    def observe(step_idx: int, states: torch.Tensor, shared: dict) -> None:
        """
        The observables of every row at `step_idx`, with the Hamiltonians of `shared`
        (`per_sample`). Occupations are computed for the whole block at once (of the
        normalised rows, as `_apply_observables` does); evaluated row by row, small
        states pay for their kernel launches many times.
        """
        callbacks = first._callbacks_at(step_idx)
        occupations = [c for c in callbacks if type(c) is Occupation]
        if occupations:
            probabilities = states.abs().square()
            probabilities /= probabilities.sum(-1, keepdim=True)
            values = torch.stack(
                [
                    probabilities.view(len(impls), 2**i, 2, -1)[:, :, 1].sum((1, 2))
                    for i in range(first.n_simulated)
                ],
                dim=-1,
            ).cpu()
            time = first.target_times[step_idx] / first.target_times[-1]
            for impl, value in zip(impls, values):
                if impl.good_qubits is not None:  # the bad atoms are in the ground state
                    simulated, value = value, value.new_zeros(impl.nqubits)
                    value[impl.good_qubits] = simulated
                for occupation in occupations:
                    impl.results._store(observable=occupation, time=time, value=value)
        if len(occupations) == len(callbacks):
            return
        for impl, state in zip(impls, states):
            # not a view: deep-copying one (`StateResult`) copies the whole block
            impl.state.data = state.clone()
            # observables such as the energy need each row's own Hamiltonian
            impl._current_H = shared[sample(impl)][2]
            impl._apply_observables(step_idx, skip=occupations)

    # at t == 0 for pulser compatibility
    observe(0, torch.stack([impl.state.data for impl in impls]), per_sample(0, 1))
    # statistics (time, memory, a log line per step) are not aggregated over
    # trajectories (AggregationMethod.SKIP): only the first trajectory records them
    first.statistics.timestep_count = len(intervals)
    stepper = EvolveMonteCarloBatch(
        [typing.cast(EvolveMonteCarlo, impl.stepper) for impl in impls]
    )
    for start, end in intervals:
        dt = first.target_times[end] - first.target_times[start]
        # the previous step's Hamiltonians (they hold diagonals) go before new ones come
        for impl in impls:
            impl._current_H = None
        shared = {}
        shared = per_sample(start, end)
        # a block's Ω, Δ, ϕ go to the device, unlike a state vector's 0-d ones: the
        # block Hamiltonian applies them as per-row tensors
        states = stepper.apply(
            dt * _TIME_CONVERSION_COEFF,
            torch.stack([impl.omega[start] for impl in impls]).to(device),
            torch.stack([impl.delta[start] for impl in impls]).to(device),
            torch.stack([impl.phi[start] for impl in impls]).to(device),
            torch.stack([shared[sample(impl)][0] for impl in impls]),
            torch.stack([shared[sample(impl)][1] for impl in impls]),
            torch.stack([impl.state.data for impl in impls]),
            first._config.krylov_tolerance,
            first.pulser_lindblads,
        )
        for impl, state in zip(impls, states):
            impl.state.data = state
        observe(end, states, shared)
        first._save_statistics(end)
    return [impl.results for impl in impls]
