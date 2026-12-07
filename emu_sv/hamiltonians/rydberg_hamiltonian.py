import math
from typing import Callable

import torch
from emu_base.math.chebyshev_exp import ChebyshevStep
from emu_sv.state_vector import StateVector


def make_interaction_diagonal(
    interaction_matrix: torch.Tensor, device: torch.device | str
) -> torch.Tensor:
    """
    Return the interaction part ∑ᵢ﹥ⱼUᵢⱼnᵢnⱼ of the Hamiltonian diagonal, as a real
    vector of length 2**N. Building it takes N(N-1)/2 passes over that vector, while
    the interaction matrix rarely changes during a sequence: the time steppers keep
    it between time steps (see `BaseStepper.interaction_diagonal`).
    """
    nqubits = interaction_matrix.shape[0]
    diag = torch.zeros(2**nqubits, dtype=torch.float64, device=device)
    for i in range(nqubits):
        diag = diag.view(2**i, 2, -1)
        i_fixed = diag[:, 1, :]
        for j in range(i + 1, nqubits):
            i_fixed = i_fixed.view(2**i, 2 ** (j - i - 1), 2, -1)
            # replacing i_j_fixed by i_fixed breaks the code :)
            i_j_fixed = i_fixed[:, :, 1, :]
            i_j_fixed += interaction_matrix[i, j]
    return diag.view(-1)


class RydbergHamiltonian:
    """Represents the Rydberg Hamiltonian for a system of interacting qubits
    driven by laser fields, including detuning, phase, and interaction terms.

    The Hamiltonian is defined as:

        H = ∑ⱼ (Ωⱼ/2)[cos(ϕⱼ) σˣⱼ + sin(ϕⱼ) σʸⱼ] - ∑ⱼ Δⱼ nⱼ + ∑_{i>j} Uᵢⱼ nᵢ nⱼ

    where:
        - Ωⱼ is the Rabi frequency on qubit j,
        - Δⱼ is the detuning on qubit j,
        - ϕⱼ is the laser phase on qubit j,
        - Uᵢⱼ is the interaction strength between qubits i and j,
        - nⱼ = |1⟩⟨1| is the number operator on qubit j.

    Attributes:
        omegas (torch.Tensor): vector of Rabi frequencies Ωⱼ / 2 for each qubit.
        deltas (torch.Tensor): vector of detunings Δⱼ for each qubit.
        phis (torch.Tensor): vector of phases ϕⱼ for each qubit.
        interaction_matrix (torch.Tensor): matrix Uᵢⱼ for pairwise interactions.
        device (torch.device): device on which all tensors are allocated.
        noise (torch.Tensor, optional): The single-qubit noise
            term -0.5i∑ⱼLⱼ†Lⱼ applied to all qubits.
            This can be computed using the `compute_noise_from_lindbladians`
            function.
        diag (torch.Tensor): diagonal contribution to the Hamiltonian (detuning + interactions),
            built on first use.
        interaction_diag (torch.Tensor): real interaction part ∑ᵢ﹥ⱼUᵢⱼnᵢnⱼ of the diagonal.
        inds (torch.Tensor): index mapping for σˣ operations.
        nqubits (int): number of qubits in the system.

    Methods:
        __mul__(vec): Applies the Hamiltonian H to a state vector |ψ⟩.
        _apply_sigma_operators_real(): Applies only σˣ terms (ϕⱼ = 0).
        _apply_sigma_operators_complex(): Applies generalized σˣ/σʸ terms (ϕⱼ ≠ 0).
        _create_diagonal(): Computes the diagonal part of H from Δⱼ and Uᵢⱼ.
        expect(state): Computes ⟨ψ|H|ψ⟩ for a given StateVector.
    """

    def __init__(
        self,
        omegas: torch.Tensor,
        deltas: torch.Tensor,
        phis: torch.Tensor,
        interaction_matrix: torch.Tensor,
        device: torch.device,
        noise: torch.Tensor | None,
        interaction_diag: torch.Tensor | None = None,
    ):
        self.nqubits: int = omegas.shape[-1]
        self.omegas: torch.Tensor = omegas / 2.0
        self.deltas: torch.Tensor = deltas
        self.phis: torch.Tensor = phis
        self.interaction_matrix: torch.Tensor = interaction_matrix
        self.device: torch.device = device
        self.noise: torch.Tensor | None = noise

        if interaction_diag is None:
            interaction_diag = make_interaction_diagonal(
                interaction_matrix.detach(), device
            )
        self.interaction_diag: torch.Tensor = interaction_diag
        self._diag: torch.Tensor | None = None
        self.inds = torch.tensor([1, 0], device=self.device)  # flips the state, for σˣ
        self.complex = bool(self.phis.any()) or noise is not None
        if self.complex:
            self.omegas_c = self.omegas * torch.exp(1.0j * self.phis)
            self.omegas_c = torch.stack((self.omegas_c, self.omegas_c.conj()), dim=-1)
            if noise is not None:
                self.omegas_c[..., 0] += noise[1, 0]
                self.omegas_c[..., 1] += noise[0, 1]

    @property
    def diag(self) -> torch.Tensor:
        """Diagonal of H (complex128), built on first use."""
        if self._diag is None:
            self._diag = self._create_diagonal()
        return self._diag

    # State-sized tensors `make_op`'s operator holds at its peak, output included:
    # `__mul__` (and the fused kernel) write into one fresh tensor, scaled in place.
    # `krylov_exp_impl` uses it to bound the memory of a call.
    working_vectors: int = 1

    def make_op(self, factor: complex) -> Callable[[torch.Tensor], torch.Tensor]:
        """Return the operator x ↦ factor·(H x), e.g. -i dt H for `krylov_exp`."""
        return lambda x: (self * x).mul_(factor)

    def make_chebyshev_step(self, factor: complex) -> ChebyshevStep | None:
        """
        An in-place recurrence step for `chebyshev_exp` with `make_op(factor)`, or
        None if there is none: `chebyshev_exp` then uses the operator alone.
        """
        return None

    def __mul__(self, vec: torch.Tensor) -> torch.Tensor:
        """
        Apply the `RydbergHamiltonian` to the input state vector, i.e. H*|ψ❭.

        - The diagonal part of the Hamiltonian (Δⱼ and Uᵢⱼ terms) is stored and
        applyed directly as H.diag*|ψ❭.
        - The off-diagonal part (Ωⱼ and ϕⱼ terms) are applied sequentially across
        qubit indices in `self._apply_sigma_operators`.

        Args:
            vec (torch.Tensor): vec (torch.Tensor): the input state vector.

        Returns:
            the resulting state vector.
        """
        # (-∑ⱼΔⱼnⱼ + ∑ᵢ﹥ⱼUᵢⱼnᵢnⱼ)|ψ❭
        result = self.diag * vec
        # ∑ⱼΩⱼ/2[cos(ϕⱼ)σˣⱼ + sin(ϕⱼ)σʸⱼ]|ψ❭
        if self.omegas.dim() > 1:  # a block of states, one H per row
            self._apply_sigma_operators_rows(result, vec)
        elif self.complex:
            self._apply_sigma_operators_complex(result, vec)
        else:
            self._apply_sigma_operators_real(result, vec)
        return result

    def _apply_sigma_operators_real(
        self, result: torch.Tensor, vec: torch.Tensor
    ) -> None:
        """
        Apply the ∑ⱼ(Ωⱼ/2)σˣⱼ operator to the input vector |ψ❭.

        Args:
            vec (torch.Tensor): the input state vector.

        Returns:
            the resulting state vector.
        """
        dim_to_act = 1
        for n, omega_n in enumerate(self.omegas):
            shape_n = (2**n, 2, 2 ** (self.nqubits - n - 1))
            vec = vec.view(shape_n)
            result = result.view(shape_n)
            result.index_add_(dim_to_act, self.inds, vec, alpha=omega_n)

    def _apply_sigma_operators_complex(
        self, result: torch.Tensor, vec: torch.Tensor
    ) -> None:
        """
        Apply the ∑ⱼΩⱼ/2[cos(ϕⱼ)σˣⱼ + sin(ϕⱼ)σʸⱼ] operator to the input vector |ψ❭.

        Args:
            vec (torch.Tensor): the input state vector.

        Returns:
            the resulting state vector.
        """
        dim_to_act = 1
        for n, c_omega_n in enumerate(self.omegas_c):
            shape_n = (2**n, 2, 2 ** (self.nqubits - n - 1))
            vec = vec.view(shape_n)
            result = result.view(shape_n)
            result.index_add_(
                dim_to_act, self.inds[0], vec[:, 0, :].unsqueeze(1), alpha=c_omega_n[0]
            )
            result.index_add_(
                dim_to_act,
                self.inds[1],
                vec[:, 1, :].unsqueeze(1),
                alpha=c_omega_n[1],
            )

    def _apply_sigma_operators_rows(
        self, result: torch.Tensor, vec: torch.Tensor
    ) -> None:
        """
        As `_apply_sigma_operators_complex`, for a block of R states (R, 2ᴺ) with
        Ωⱼ, ϕⱼ of shape (R, N): the coefficients differ between rows, so they are
        applied as a per-row product instead of the scalar `alpha` of `index_add_`.
        """
        coefs = self.omegas_c if self.complex else torch.stack((self.omegas,) * 2, -1)
        rows = vec.shape[:-1]
        for n in range(self.nqubits):
            shape_n = (*rows, 2**n, 2, 2 ** (self.nqubits - n - 1))
            vec_n, result_n = vec.view(shape_n), result.view(shape_n)
            coef = coefs[..., n, :, None, None]  # (R, 2, 1, 1)
            result_n[..., 1, :].addcmul_(vec_n[..., 0, :], coef[:, 0])
            result_n[..., 0, :].addcmul_(vec_n[..., 1, :], coef[:, 1])

    def _create_diagonal(self) -> torch.Tensor:
        """
        Return the diagonal elements of the Rydberg Hamiltonian matrix

            H.diag = -∑ⱼΔⱼnⱼ + ∑ᵢ﹥ⱼUᵢⱼnᵢnⱼ

        from the real interaction part `interaction_diag`.
        """
        diag = self.interaction_diag.to(torch.complex128)
        rows = diag.shape[:-1]  # () for a state vector, (R,) for a block of R rows

        if self.noise is not None:
            for i in range(self.nqubits):
                diag = diag.view(*rows, 2**i, 2, -1)
                diag[..., 0, :] += self.noise[0, 0]
                diag[..., 1, :] += self.noise[1, 1]

        for i in range(self.nqubits):
            diag = diag.view(*rows, 2**i, 2, -1)
            i_fixed = diag[..., 1, :]
            # a 0-d Δᵢ for a state vector: it may stay on the CPU, unlike a block's
            i_fixed -= self.deltas[:, i, None, None] if rows else self.deltas[i]
        return diag.view(*rows, -1)

    def spectral_bounds(
        self,
    ) -> tuple[torch.Tensor, float, float, float, float, float]:
        """
        Return the diagonal d of H and bounds on its numerical range, as
        (d, lower, upper, radius, im_lower, im_upper):

        - lower ≤ Re ≤ upper, from min/max of Re(d) ∓ R with R = ∑ⱼ|Ωⱼ|/2
          (Gershgorin), whatever the phases ϕⱼ. The Hermitian part of H is the
          noiseless Hamiltonian (`noise` = -iΓ with Γ = ½∑L†L Hermitian), so the
          noiseless bounds hold with noise too. radius = R is zero exactly when
          the noiseless part of H is diagonal.
        - im_lower ≤ Im ≤ im_upper: Im of the numerical range is -⟨Γ⟩, and
          Γ = ∑ⱼ gⱼ with the same 2×2 PSD matrix g = i·noise on every qubit, so
          its spectrum is exactly [n·λmin(g), n·λmax(g)]. (0, 0) without noise.

        d is a new complex128 tensor, like `diag`, so it can be handed to `shifted`
        instead of being built again.
        """
        d = self._create_diagonal()
        return (d, *self._bounds(d.real), *self.imag_bounds())

    def _bounds(self, real_diag: torch.Tensor) -> tuple[float, float, float]:
        """(min(d) - R, max(d) + R, R) for `spectral_bounds`, with a single sync."""
        d_min, d_max = torch.aminmax(real_diag)
        radius = self.omegas.abs().sum(-1).max().to(real_diag)  # max over a block's rows
        d_min, d_max, radius = torch.stack((d_min, d_max, radius)).tolist()
        return d_min - radius, d_max + radius, radius

    def imag_bounds(self) -> tuple[float, float]:
        """(im_lower, im_upper) of `spectral_bounds`: -(max, min) eigenvalue of Γ."""
        if self.noise is None:
            return 0.0, 0.0
        g = (1j * self.noise).cpu()  # noise = -i g with g Hermitian PSD
        g00, g11 = g[0, 0].real.item(), g[1, 1].real.item()
        off = abs(complex((g[0, 1] + g[1, 0].conj()).item())) / 2  # roundoff-symmetric
        mean, half = (g00 + g11) / 2, math.hypot((g00 - g11) / 2, off)
        return -self.nqubits * (mean + half), -self.nqubits * (mean - half)

    def shifted(
        self, shift: complex, diag: torch.Tensor | None = None
    ) -> "RydbergHamiltonian":
        """
        Return H - shift·𝟙, of the same type as H (so with the same kernel). The
        imaginary part of the shift (which centres the noise decay, see `Chebyshev`)
        goes into the noise term: `_create_diagonal` adds the noise diagonal once
        per qubit, so subtracting i·Im(shift)/nqubits from it shifts the whole
        diagonal by i·Im(shift) exactly, and `interaction_diag` stays real.

        `diag`, if given, must be the diagonal d of H returned by `spectral_bounds`:
        it is shifted in place and becomes the diagonal of the result, which saves
        building it again.
        """
        shift = complex(shift)
        noise = self.noise
        if shift.imag != 0.0:
            assert noise is not None  # an imaginary shift only arises with noise
            noise = noise - 1j * (shift.imag / self.nqubits) * torch.eye(
                2, dtype=noise.dtype, device=noise.device
            )
        res = type(self)(
            omegas=2.0 * self.omegas,  # the constructor halves them, exactly
            deltas=self.deltas,
            phis=self.phis,
            interaction_matrix=self.interaction_matrix,
            device=self.device,
            noise=noise,
            interaction_diag=self.interaction_diag - shift.real,
        )
        if diag is not None:
            res._diag = diag.sub_(shift)
        return res

    def expect(self, state: StateVector) -> torch.Tensor:
        """Return the energy expectation value E=❬ψ|H|ψ❭"""
        assert isinstance(
            state, StateVector
        ), "Currently, only expectation values of StateVectors are supported"
        en = torch.vdot(state.data, self * state.data)
        if self.noise is None:
            assert torch.allclose(en.imag, torch.zeros_like(en.imag), atol=1e-8)
        return en.real  # if there is lindblad noise, there is non-zero imaginary part.
