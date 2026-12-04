import cmath
import math
from decimal import Decimal
from unittest.mock import Mock

import pytest
import torch

from emu_base.math.chebyshev_exp import chebyshev_exp, exp_chebyshev_coefficients
from test.utils_testing import (
    EPS,
    chebyshev_coefficients_exact,
    chebyshev_rounding_bound,
    chebyshev_weighted_tails,
    matrix_exp_error,
)

dtype = torch.complex128
# Bound on the |J_k| error of the Miller recurrence; for the alpha of these tests, the
# largest error against chebyshev_coefficients_exact is 1.3e-16.
MILLER_ERROR = 4e-16
# The code sums the tail in double precision from Bessel values with a small relative
# error; cases whose exact tail is this close (relative) to the tolerance are refused.
TAIL_MARGIN = Decimal("1e-6")


def checked_truncation_index(alpha: float, tolerance: float) -> int:
    """
    Smallest K with sum_{k>K} |c_k| <= tolerance, from the exact tails, refusing (as a
    test error) cases where rounding in the code under test could legitimately move K.
    """
    _, tails = chebyshev_coefficients_exact(alpha)
    tol = Decimal(tolerance)
    K = next(k for k, tail in enumerate(tails) if tail <= tol)
    assert tails[K] < tol * (1 - TAIL_MARGIN), "test case too close to the threshold"
    assert K == 0 or tails[K - 1] > tol * (1 + TAIL_MARGIN), "test case too close"
    return K


@pytest.mark.parametrize(
    "alpha", [0.0, 1e-10, 3e-6, 0.5, 1.0, 7.3, 50.0, 300.0, -7.3, -300.0]
)
@pytest.mark.parametrize("tolerance", [1e-4, 1e-8, 1e-12, 1e-14])
def test_exp_chebyshev_coefficients_match_oracle(alpha: float, tolerance: float) -> None:
    """
    Values, signs of (-i)^k, factor 2 on k >= 1, conjugation for alpha < 0, minimal K,
    including the series tolerances used by the steps.
    """
    expected, _ = chebyshev_coefficients_exact(alpha)
    K = checked_truncation_index(alpha, tolerance)

    coefs = exp_chebyshev_coefficients(alpha, tolerance)
    assert all(isinstance(c, complex) for c in coefs)
    assert len(coefs) == K + 1  # smallest K with sum_{k>K} |c_k| <= tolerance
    # Budget per coefficient: Miller error on J_k, doubled for c_k, plus the rounding of
    # the exact oracle to double (eps |c_k| / 2 <= eps). Both tolerances explicit;
    # atol = 2x the budget. A sign or factor-2 bug changes some c_k by ~0.1.
    atol = 2 * (2 * MILLER_ERROR + EPS)
    torch.testing.assert_close(
        torch.tensor(coefs, dtype=dtype), expected[: K + 1], rtol=0.0, atol=atol
    )


@pytest.mark.parametrize(
    "alpha, rho",  # pairs keep rho^length * 1e-30 below the oracle's validity
    [(0.5, 1.5), (7.3, 1.2), (7.3, 1.0 + 1e-8), (50.0, 1.05), (-50.0, 1.05)],
)
@pytest.mark.parametrize("tolerance", [1e-8, 1e-12])
def test_exp_chebyshev_coefficients_rho(
    alpha: float, rho: float, tolerance: float
) -> None:
    """
    For rho > 1 (operator with numerical range in the Bernstein ellipse E_rho), the
    coefficient values are unchanged; only the truncation moves, to the smallest K
    with sum_{k>K} |c_k| rho^k <= tolerance.
    """
    expected, _ = chebyshev_coefficients_exact(alpha)
    weighted_tails = chebyshev_weighted_tails(alpha, rho)
    tol = Decimal(tolerance)
    K = next(k for k, tail in enumerate(weighted_tails) if tail <= tol)
    assert weighted_tails[K] < tol * (1 - TAIL_MARGIN), "test case too close"
    assert K == 0 or weighted_tails[K - 1] > tol * (
        1 + TAIL_MARGIN
    ), "test case too close"

    coefs = exp_chebyshev_coefficients(alpha, tolerance, rho)
    assert len(coefs) == K + 1
    assert len(coefs) >= len(exp_chebyshev_coefficients(alpha, tolerance))
    atol = 2 * (2 * MILLER_ERROR + EPS)
    torch.testing.assert_close(
        torch.tensor(coefs, dtype=dtype), expected[: K + 1], rtol=0.0, atol=atol
    )


@pytest.mark.parametrize("alpha", [math.nan, math.inf, -math.inf])
def test_exp_chebyshev_coefficients_rejects_non_finite(alpha: float) -> None:
    with pytest.raises(ValueError):
        exp_chebyshev_coefficients(alpha, 1e-10)


@pytest.mark.parametrize(
    "alpha, tolerance, expected",
    [
        (1e-150, 1e-12, [1.0]),
        (-1e-300, 1e-12, [1.0]),
        (1e-150, 1e-200, [1.0, -1e-150j]),  # |c_2| = alpha^2 / 4 <= tolerance
        (-1e-300, 1e-310, [1.0, 1e-300j]),
    ],
)
def test_exp_chebyshev_coefficients_tiny_alpha(
    alpha: float, tolerance: float, expected: list[complex]
) -> None:
    """J_0 = 1 and J_1 = alpha / 2 in double precision, without overflow."""
    assert exp_chebyshev_coefficients(alpha, tolerance) == expected


@pytest.mark.usefixtures("restore_rng_state")
@pytest.mark.parametrize("alpha", [1e-10, 3e-6, 0.5, 7.3, 50.0, -7.3])
@pytest.mark.parametrize("tolerance", [1e-6, 1e-9])
@pytest.mark.parametrize("widening", [0.0, 0.3])
@pytest.mark.parametrize("with_step", [False, True])
def test_chebyshev_exp_matches_matrix_exp(
    alpha: float, tolerance: float, widening: float, with_step: bool
) -> None:
    """
    phase * sum_k c_k T_k(op / 2) v, for op = 2 (h - c) / r, against the same truncated
    series built from the exact coefficients in the eigenbasis of op / 2 (any missing,
    extra or wrong term shows at the scale |c_K| >= ~tolerance), and against matrix_exp.
    widening = 0: bounds at the extreme eigenvalues (worst case for the rounding of the
    recurrence); widening > 0: loose, off-centre bounds as given by Gershgorin.
    alpha = 1e-10 gives K = 0 (op never applied), alpha = 3e-6 gives K = 1.
    with_step: the terms from T_3 are computed by an in-place recurrence step.
    """
    torch.manual_seed(1337)
    dim = 16
    x = torch.randn(dim, dim, dtype=dtype)
    # spectrum away from 0, so that the phase exp(-i dt c) is not trivial
    h = (x + x.mH) / 2 + 3.0 * torch.eye(dim, dtype=dtype)
    eigs = torch.linalg.eigvalsh(h)
    # eigvalsh is backward stable (|error| <~ dim eps ||h||): widen by 4x that so that
    # the spectrum of op / 2 stays inside [-1, 1], where |T_k| <= 1.
    slack = 4 * dim * EPS * eigs.abs().max().item()
    width = (eigs[-1] - eigs[0]).item()
    lower = eigs[0].item() - slack - widening * width
    upper = eigs[-1].item() + slack + 0.7 * widening * width
    c, r = (upper + lower) / 2, (upper - lower) / 2
    dt = alpha / r
    phase = cmath.exp(-1j * dt * c)
    m = 2 * (h - c * torch.eye(dim, dtype=dtype)) / r
    op = Mock(side_effect=lambda y: m @ y)

    v = torch.randn(dim, dtype=dtype)
    v *= 3.7 / v.norm()  # not normalised
    v_copy = v.clone()
    K = checked_truncation_index(alpha, tolerance)
    exact, tails = chebyshev_coefficients_exact(alpha)
    coefs = exact[: K + 1]
    lam, vecs = torch.linalg.eigh(m / 2)
    theta = torch.arccos(lam.clamp(-1.0, 1.0))
    k = torch.arange(K + 1, dtype=torch.float64)
    p = (coefs * torch.cos(k * theta[:, None])).sum(dim=1)
    series = phase * (vecs @ (p * (vecs.mH @ v)))
    expected = torch.linalg.matrix_exp(-1j * dt * h) @ v

    # Budget (2-norm, per unit of ||v||), rounding only:
    # - recurrence: local error per term <= eps (dim * max row sum of |m| + 3) (dense
    #   product of dim terms, one subtraction, one scaling), chebyshev_rounding_bound;
    # - coefficients: (K + 1) (2 MILLER_ERROR + eps), as in the coefficient test;
    # - reference series (estimate): eigh backward error dim eps ||m / 2|| moves p(m / 2)
    #   by <= max|p'| ~ |alpha| + 1 times it; cos(k arccos): (2 pi k + 2) eps |c_k|;
    #   products with the eigenvectors: 3 dim eps.
    # atol = 3x the budget; truncation (tail(K) <= tolerance) only against matrix_exp.
    local = EPS * (dim * m.abs().sum(dim=1).max().item() + 3)
    a = coefs.abs()
    rounding = (
        chebyshev_rounding_bound(coefs, local)
        + (K + 1) * (2 * MILLER_ERROR + EPS)
        + (abs(alpha) + 1) * dim * EPS * lam.abs().max().item()
        + float((a * (2 * math.pi * k + 2)).sum()) * EPS
        + 3 * dim * EPS
    )
    norm = v.norm().item()

    def step_in_place(
        cur: torch.Tensor, prev: torch.Tensor, acc: torch.Tensor, coef: torch.Tensor
    ) -> None:
        assert coef.shape == (1,) and coef.dtype == acc.dtype
        assert prev.data_ptr() != v.data_ptr()  # never the input
        prev.neg_().add_(m @ cur)
        acc.add_(coef * prev)

    step = Mock(side_effect=step_in_place) if with_step else None
    out = chebyshev_exp(op, v, alpha, phase, tolerance, step=step)

    if step is None:
        assert op.call_count == K  # one application of op per term T_1 ... T_K
    else:  # T_1 and T_2 by op (the term before T_2 is the input), the rest in place
        assert op.call_count == min(K, 2)
        assert step.call_count == max(K - 2, 0)
    assert torch.equal(v, v_copy)  # input not written
    assert out.data_ptr() != v.data_ptr()  # a new tensor, never v itself
    torch.testing.assert_close(
        torch.linalg.vector_norm(out - series),
        torch.zeros((), dtype=torch.float64),
        rtol=0.0,
        atol=3 * norm * rounding,
    )
    end_to_end = float(tails[K]) + 3 * (rounding + matrix_exp_error(h, dt))
    torch.testing.assert_close(
        torch.linalg.vector_norm(out - expected),
        torch.zeros((), dtype=torch.float64),
        rtol=0.0,
        atol=norm * end_to_end,
    )


def test_exp_chebyshev_coefficients_tiny_alpha_rho() -> None:
    """The tiny-alpha early exit compares the rho-weighted |c_1| to the tolerance."""
    assert exp_chebyshev_coefficients(1e-150, 1e-12, rho=2.0) == [1.0]
    assert exp_chebyshev_coefficients(1e-150, 1e-151, rho=2.0) == [1.0, -1e-150j]


@pytest.mark.usefixtures("restore_rng_state")
@pytest.mark.parametrize(
    "alpha, eps_im",  # pairs keep |alpha| ln(rho) ~ |alpha| sqrt(eps_im) <= ~4,
    [  # as the caller guarantees through CHEBYSHEV_MAX_LOG_GROWTH substepping
        (0.5, 0.05),
        (7.3, 0.05),
        (7.3, 2.5e-3),
        (50.0, 2.5e-3),
        (-50.0, 2.5e-3),
        (50.0, 1e-4),
    ],
)
def test_chebyshev_exp_non_hermitian_matches_matrix_exp(
    alpha: float, eps_im: float
) -> None:
    """
    exp(-i alpha A) v against matrix_exp for a non-Hermitian A = H - i G (G PSD, as
    the Monte Carlo effective Hamiltonian), with the numerical range of A normalised
    into [-1, 1] x [-eps, eps] by a complex shift, and rho the smallest Bernstein
    ellipse containing that rectangle. The error bound is (1 + sqrt(2)) tolerance
    (Crouzeix-Palencia) plus roundoff amplified by at most rho^K.
    """
    torch.manual_seed(1337)
    dim = 16
    tolerance = 1e-12
    x = torch.randn(dim, dim, dtype=dtype)
    h = (x + x.mH) / 2 + 3.0 * torch.eye(dim, dtype=dtype)
    eigs = torch.linalg.eigvalsh(h)
    slack = 4 * dim * EPS * eigs.abs().max().item()
    lower, upper = eigs[0].item() - slack, eigs[-1].item() + slack
    r = (upper - lower) / 2
    # diagonal PSD noise part, with spread 2 eps_im r after normalisation by r
    g = torch.diag(torch.rand(dim, dtype=torch.float64) * 2 * eps_im * r).to(dtype)
    im_lower, im_upper = -g.real.diagonal().max().item(), -g.real.diagonal().min().item()
    a = h - 1j * g

    shift = complex((upper + lower) / 2, (im_upper + im_lower) / 2)
    epsilon = (im_upper - im_lower) / (2 * r)
    s = epsilon * (epsilon + math.sqrt(epsilon * epsilon + 4.0)) / 2
    rho = math.sqrt(1.0 + s) + math.sqrt(s)
    dt = alpha / r
    phase = cmath.exp(-1j * dt * shift)
    m = 2 * (a - shift * torch.eye(dim, dtype=dtype)) / r

    v = torch.randn(dim, dtype=dtype)
    v *= 3.7 / v.norm()

    out = chebyshev_exp(lambda y: m @ y, v, alpha, phase, tolerance, rho)

    expected = torch.linalg.matrix_exp(-1j * dt * a) @ v
    # truncation <= (1 + sqrt(2)) tolerance over the numerical range, plus a roundoff
    # allowance for the ~e^4 worst-case growth of the recurrence (see the pairs above)
    budget = (1 + math.sqrt(2)) * tolerance + 1e-11
    assert torch.linalg.vector_norm(out - expected).item() <= v.norm().item() * budget
