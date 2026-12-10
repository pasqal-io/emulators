import math
import torch
import random
from typing import cast
from emu_base.math.brents_root_finding import BrentsRootFinder
from emu_base.jump_lindblad_operators import compute_noise_from_lindbladians
from emu_sv.hamiltonians import RydbergHamiltonian, RydbergLindbladian
from emu_sv.algebra import apply, expect_batch
from emu_sv.time_evolution import BaseStepper, Exponentiation
from .torch import DifferentiableStateVectorEvolution

JUMP_TIME_TOLERANCE_FRACTION = 0.1
# The largest drop of ln‖ψ‖² over a chunk of the Monte Carlo jump search that may
# contain a jump (see `EvolveMonteCarlo.jump_search_step`), whatever the state: d ln‖ψ‖²/dt
# ≥ 2·im_lower. Locating a jump evolves backwards within a chunk, which amplifies the
# relative error of the state by up to e^MC_MAX_LOG_DECAY ≈ 7: over a longer step,
# evolving back from a strongly decayed state is ill-conditioned. The chunks are
# normally shorter, set by the predicted jump time; this cap matters when that
# prediction is far off, e.g. from a state with no decay yet whose decay rate then
# rises (a quench from all-g under relaxation). Benchmarked over qubit numbers, noise
# types, rates and quench parameters, 2 is within 0.7-1.1x of the fastest fixed cap
# without prediction, 4 up to 1.4x at low rates.
MC_MAX_LOG_DECAY = 2.0
# A chunk of the jump search ends this many times further than the jump time predicted
# from the current decay rate of the norm (see `EvolveMonteCarlo.jump_search_step`),
# so that the jump usually falls in it, near its end: Brent's method then starts from
# a tight bracket, and the evolution past the jump that it has to undo is short. In
# the same benchmarks, 1.2 beat 1.5, 2 and 3 in nearly every case.
MC_JUMP_PREDICTION_MARGIN = 1.2


class EvolveStateVector(BaseStepper):
    def __init__(
        self,
        exponentiator: Exponentiation,
        max_krylov_dim: int,
        hamiltonian_type: type[RydbergHamiltonian],
    ) -> None:
        super().__init__(exponentiator, max_krylov_dim)
        self.hamiltonian_type = hamiltonian_type

    def get_hamiltonian(
        self,
        omegas: torch.Tensor,
        deltas: torch.Tensor,
        phis: torch.Tensor,
        pulser_lindblads: list[torch.Tensor],
        interaction_matrix: torch.Tensor,
        device: torch.device,
    ) -> RydbergHamiltonian:
        return DifferentiableStateVectorEvolution.get_hamiltonian(
            omegas=omegas,
            deltas=deltas,
            phis=phis,
            interaction_matrix=interaction_matrix,
            device=device,
            hamiltonian_type=self.hamiltonian_type,
        )

    def apply(
        self,
        dt: float,
        omegas: torch.Tensor,
        deltas: torch.Tensor,
        phis: torch.Tensor,
        full_interaction_matrix: torch.Tensor,
        state: torch.Tensor,
        krylov_tolerance: float,
        pulser_lindblads: list[torch.Tensor],
    ) -> tuple[torch.Tensor, RydbergHamiltonian]:
        return cast(
            tuple[torch.Tensor, RydbergHamiltonian],
            DifferentiableStateVectorEvolution.apply(
                dt,
                omegas,
                deltas,
                phis,
                full_interaction_matrix,
                state,
                krylov_tolerance,
                self.max_krylov_dim,
                self.exponentiator,
                self.interaction_diagonal(full_interaction_matrix, state.device),
                self.hamiltonian_type,
            ),
        )


class EvolveDensityMatrix(BaseStepper):
    """Evolution of a density matrix under a Lindbladian operator."""

    def __init__(
        self,
        exponentiator: Exponentiation,
        max_krylov_dim: int,
    ) -> None:
        super().__init__(exponentiator, max_krylov_dim)

    def get_hamiltonian(
        self,
        omegas: torch.Tensor,
        deltas: torch.Tensor,
        phis: torch.Tensor,
        pulser_lindblads: list[torch.Tensor],
        interaction_matrix: torch.Tensor,
        device: torch.device,
    ) -> RydbergLindbladian:
        return RydbergLindbladian(
            omegas=omegas,
            deltas=deltas,
            phis=phis,
            pulser_lindblads=pulser_lindblads,
            interaction_matrix=interaction_matrix,
            device=device,
        )

    def apply(
        self,
        dt: float,
        omegas: torch.Tensor,
        deltas: torch.Tensor,
        phis: torch.Tensor,
        full_interaction_matrix: torch.Tensor,
        state: torch.Tensor,
        krylov_tolerance: float,
        pulser_lindblads: list[torch.Tensor],
    ) -> tuple[torch.Tensor, RydbergLindbladian]:
        ham = self.get_hamiltonian(
            omegas=omegas,
            deltas=deltas,
            phis=phis,
            pulser_lindblads=pulser_lindblads,
            interaction_matrix=full_interaction_matrix,
            device=state.device,
        )
        return self.exponentiator(ham, dt, state, krylov_tolerance), ham


class EvolveMonteCarlo(BaseStepper):
    """
    Evolution of a state vector under Monte Carlo quantum jumps.

    A jump time is located to `JUMP_TIME_TOLERANCE_FRACTION` of the time step, or
    to `jump_time_tolerance` if that is smaller: the backend sets it from the
    configured step, so fusing time steps does not coarsen the jump times.

    The jumps are searched for in chunks, see `jump_search_step`: a chunk in which
    the bounds on the decay rate rule out a jump is taken whole; one that may contain
    a jump ends a bit after the jump time predicted from the current decay rate, so
    the bracket of Brent's method is tight, and spans at most e^-MC_MAX_LOG_DECAY of
    decay: Brent's method evolves backwards from the end of a chunk, and doing so
    from a state decayed over a long (fused) step would amplify its roundoff beyond
    any precision.
    """

    def __init__(
        self,
        exponentiator: Exponentiation,
        max_krylov_dim: int,
        hamiltonian_type: type[RydbergHamiltonian],
        jump_time_tolerance: float | None = None,
    ) -> None:
        super().__init__(exponentiator, max_krylov_dim)
        self.hamiltonian_type = hamiltonian_type
        self.jump_time_tolerance = jump_time_tolerance
        self.jump_threshold = random.uniform(0.0, 1.0)

    def get_hamiltonian(
        self,
        omegas: torch.Tensor,
        deltas: torch.Tensor,
        phis: torch.Tensor,
        pulser_lindblads: list[torch.Tensor],
        interaction_matrix: torch.Tensor,
        device: torch.device,
        interaction_diag: torch.Tensor | None = None,
    ) -> RydbergHamiltonian:
        return self.hamiltonian_type(
            omegas=omegas,
            deltas=deltas,
            phis=phis,
            interaction_matrix=interaction_matrix,
            device=device,
            noise=compute_noise_from_lindbladians(pulser_lindblads),
            interaction_diag=interaction_diag,
        )

    def jump_search_step(
        self,
        state: torch.Tensor,
        ham: RydbergHamiltonian,
        norm2: float,
        remaining: float,
        im_bounds: tuple[float, float],
        min_step: float,
    ) -> float:
        """
        The length of the next chunk of the jump search, from `state`, of squared norm
        `norm2`, with `remaining` time left in the step. Under H = H₀ - iΓ, the decay
        rate d ln‖ψ‖²/dt = 2·Im⟨ψ|H|ψ⟩/‖ψ‖² lies within 2·`im_bounds` (`imag_bounds`):
        ‖ψ‖² cannot reach the jump threshold before t_min = ln(‖ψ‖²/threshold) /
        (2|im_lower|), and reaches it by t_max, the same with im_upper. So the chunk
        - is all the remaining time if t_min covers it: no jump can happen, and nothing
          is computed. With unfused steps at realistic rates, this is nearly every step.
        - otherwise ends `MC_JUMP_PREDICTION_MARGIN` times further than the jump time
          predicted from the current decay rate (one product with H), within
          [t_min, t_max], and spans at most `MC_MAX_LOG_DECAY` of decay unless it is
          t_min, which contains no jump for Brent's method to evolve back over.
        These bounds need no product with H: a batched solver can get them for all
        trajectories at once.
        """
        im_lower, im_upper = im_bounds
        if im_lower == 0.0:
            return remaining  # no decay, no jump
        log_gap = math.log(max(norm2 / self.jump_threshold, 1.0))
        # a bit short of the bound, so that roundoff cannot cross the threshold
        no_jump = 0.99 * log_gap / (2.0 * -im_lower)
        if no_jump >= remaining:
            return remaining
        longest = MC_MAX_LOG_DECAY / (2.0 * -im_lower)
        if im_upper < 0.0:
            longest = min(longest, log_gap / (2.0 * -im_upper))
        decay = -2.0 * float(torch.vdot(state, ham * state).imag)
        predicted = norm2 * log_gap / decay if decay > 0.0 else math.inf
        return max(min_step, no_jump, min(longest, MC_JUMP_PREDICTION_MARGIN * predicted))

    def evolve(
        self,
        dt: float,
        hamiltonian: RydbergHamiltonian,
        state: torch.Tensor,
        krylov_tolerance: float,
    ) -> torch.Tensor:
        return self.exponentiator(hamiltonian, dt, state, krylov_tolerance)

    def do_quantum_jump(
        self,
        state: torch.Tensor,
        lindblad_ops: list[torch.Tensor],
        aggregated_lindblad_ops: torch.Tensor,
        n_qubits: int,
    ) -> torch.Tensor:
        jump_operator_weights = expect_batch(
            state, aggregated_lindblad_ops, n_qubits
        ).real
        jumped_qubit_index, jump_operator = random.choices(
            [(qubit, op) for qubit in range(n_qubits) for op in lindblad_ops],
            weights=jump_operator_weights.view(-1).tolist(),
        )[0]

        state = apply(state, jumped_qubit_index, jump_operator)

        state *= 1 / torch.linalg.vector_norm(state)

        norm_after_normalizing = torch.linalg.vector_norm(state).item()

        self.jump_threshold = random.uniform(0.0, norm_after_normalizing**2)
        return state

    def apply(
        self,
        dt: float,
        omegas: torch.Tensor,
        deltas: torch.Tensor,
        phis: torch.Tensor,
        full_interaction_matrix: torch.Tensor,
        state: torch.Tensor,
        krylov_tolerance: float,
        pulser_lindblads: list[torch.Tensor],
    ) -> tuple[torch.Tensor, RydbergHamiltonian]:
        if torch.is_grad_enabled() and (
            any(
                t.requires_grad
                for t in (state, omegas, deltas, phis, full_interaction_matrix)
            )
            or any(op.requires_grad for op in pulser_lindblads)
        ):
            raise NotImplementedError(
                "Gradients are not supported with Monte Carlo quantum jumps: the time "
                "of each jump depends on the parameters, and that dependence is not "
                "differentiated. Detach the initial state, the sequence parameters "
                "and the noise operators to run without gradients."
            )
        ham = self.get_hamiltonian(
            omegas=omegas,
            deltas=deltas,
            phis=phis,
            pulser_lindblads=pulser_lindblads,
            interaction_matrix=full_interaction_matrix,
            device=state.device,
            interaction_diag=self.interaction_diagonal(
                full_interaction_matrix, state.device
            ),
        )

        current_time = 0.0
        tol = dt * JUMP_TIME_TOLERANCE_FRACTION
        if self.jump_time_tolerance is not None:
            tol = min(tol, self.jump_time_tolerance)
        new_norm_gap = torch.linalg.vector_norm(state).item() ** 2 - self.jump_threshold
        stacked = torch.stack(pulser_lindblads)
        # The below is used for batch computation of noise collapse weights.
        aggregated_lindblad_ops = stacked.conj().transpose(1, 2) @ stacked

        im_bounds = ham.imag_bounds()
        while abs(dt - current_time) > 1e-5:
            old_norm_gap = new_norm_gap
            chunk = self.jump_search_step(
                state,
                ham,
                norm2=new_norm_gap + self.jump_threshold,
                remaining=dt - current_time,
                im_bounds=im_bounds,
                min_step=tol,
            )
            # the last chunk takes what is left, not a roundoff-sized remainder
            chunk_end = (
                dt if dt - current_time <= chunk * (1 + 1e-9) else current_time + chunk
            )
            state = self.evolve(chunk_end - current_time, ham, state, krylov_tolerance)

            new_norm_gap = (
                torch.linalg.vector_norm(state).item() ** 2 - self.jump_threshold
            )
            if new_norm_gap > 0.0:
                current_time = chunk_end
            else:
                chunk_start, current_time = current_time, chunk_end
                # When the jump time is predicted exactly (a uniform decay of the norm,
                # e.g. without drive), the norm can end the chunk exactly on the
                # threshold: the jump is then at the end of the chunk, already reached.
                root_finder = (
                    BrentsRootFinder(
                        start=chunk_start,
                        end=chunk_end,
                        f_start=old_norm_gap,
                        f_end=new_norm_gap,
                        epsilon=tol,
                    )
                    if new_norm_gap < 0.0
                    else None
                )
                while root_finder is not None and not root_finder.is_converged(
                    tolerance=tol
                ):
                    target_time = root_finder.get_next_abscissa()
                    state = self.evolve(
                        target_time - current_time, ham, state, krylov_tolerance
                    )
                    current_time = target_time
                    new_norm_gap = (
                        torch.linalg.vector_norm(state).item() ** 2 - self.jump_threshold
                    )
                    root_finder.provide_ordinate(current_time, new_norm_gap)

                state = self.do_quantum_jump(
                    state, pulser_lindblads, aggregated_lindblad_ops, len(omegas)
                )
                new_norm_gap = (
                    torch.linalg.vector_norm(state).item() ** 2 - self.jump_threshold
                )
        return state, ham
