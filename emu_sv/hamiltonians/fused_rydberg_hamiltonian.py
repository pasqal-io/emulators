"""
`FusedRydbergHamiltonian` and its fused GPU kernels (needs Triton).

The torch implementation applies H in N + 1 passes over the state: one for the
diagonal, then one `index_add_` per qubit. `_apply` computes each output amplitude in
a single pass: it reads ψ at the amplitude and at its N single-bit-flip neighbours,
and writes the result once. The full diagonal (interaction, detuning and noise) is
built once per Hamiltonian by `_make_diagonal`, so the loop over the neighbours only
does the off-diagonal terms.

The kernels are only used when Triton can be imported (it ships with the CUDA builds
of torch on Linux) and the state is a complex128 CUDA vector: `SVBackendImpl` then
picks `FusedRydbergHamiltonian`, and otherwise `RydbergHamiltonian` with its torch
implementation (CPU, macOS, Windows, no Triton).

Notes on the triton programming model:

On a CUDA gpu, each parallel execution of the code is called a thread, and threads are
grouped in blocks. Each thread must execute exactly the same instructions but
potentially on different data. Similar to a broadcasting statement in numpy, writing
c=a+b for two arrays does many single adds, but the two input elements are at a different
location and so is the output. Consequently, in triton each CUDA block is called a
program and you write each program using broadcast semantics on a vector.
You launch a kernel as `kernel[(n_blocks_to_use,)]` and then get the program id at
runtime using `tl.program_id`. From this you can compute what subset of the data
that program needs to operate on.

Cache blocking:

The kernel is bound by memory bandwidth, and x[k ^ bit_n] is only cheap when it is
still in the L2 cache of the GPU. Programs run roughly in the order of their id, so
when program p handles block p of the state, the cache holds a window of the state
around k, and you have to reuse it as much as possible before working on output
indices that require a different window.

For n such that 2**n fits within the cache window
organize blocks as follows, and loop over n:

                 | first block of v   | second block of v   | ... |
permute with ^(2**n)        ↓                   ↓
                 | first block of out | second block of out | ... |

Each block will operate only on the corresponding window, which will fit in cache,
and as you loop over n, the cache is reused. This moves 40 bytes per index of out.
For the high qubits, for each n a block of out would read from a different cache window,
and you need DRAM accesses for each iteration.  So loop as follows instead:



For large states, H is therefore applied in two passes. The first one does the
diagonal and the low bits, in the order above. The second one adds the terms of the
h leading qubits (`_high_qubits`), and visits the blocks in a different
order (`_high_pass_offsets`): seeing the state as a matrix with a row for each value
of the h leading bits, it goes column by column instead of row by row. The 2^h
blocks of a column are each other's neighbours for all h leading bits, and they are
handled by 2^h consecutive programs, so each of them is read from DRAM once and
found in the cache the other h times.

Per basis state, this moves 40 + 48 bytes through DRAM (x, real diagonal and out;
then x and out twice), where a single pass moves 40 + 16*(num bits that overflow L2)


Chebyshev recurrence:

`chebyshev_exp` computes each term as out = op(cur) - prev, acc += coef·out. As
torch operations after the kernel, the subtraction and the sum each move another 48
bytes per basis state. `_apply_kernel` can do both itself (`_recurrence_step`): it
writes the new term over prev, which each thread reads before it writes, and the
pass that runs last also updates acc. That is the pass of the low bits, the one
of the leading bits running first here: the accumulator is extra DRAM traffic, and
the pass of the low bits has room for it, being bound by the latency of its loads
rather than by DRAM bandwidth (on an A100, this order is as fast or faster for every
split of 21 to 28 qubits).
"""

import functools
import logging
from typing import Callable

import torch
from emu_base.math.chebyshev_exp import ChebyshevStep
from emu_sv.hamiltonians.rydberg_hamiltonian import RydbergHamiltonian

try:
    import triton  # type: ignore
    import triton.language as tl  # type: ignore
except ImportError:
    triton = None

# Largest number of basis states per program (see `_block`): 1024 is the most threads
# a CUDA block can have.
MAX_BLOCK = 1024
# From this many qubits, offsets into the interleaved (re, im) float64 view
# no longer fit in 32 bits.
WIDE_QUBITS = 30
# Cache blocking (see the module docstring and `_high_qubits`), fitted to timings
# on an A100 (40 MB L2 cache) of 21 to 28 qubits.
# The pass of the leading bits finds the 2^h blocks of a column in the cache up to
# h = 10; every size measured loses 13 to 17 % with 11.
MAX_HIGH_QUBITS = 10
# out = s·(H x): two passes from this many qubits, the second one with this many
# leading bits. The pass of the low bits is bound by the latency of its loads, so it
# gains from every bit moved out of it; 9 is best for 24, 26 and 28 qubits. With 23
# qubits, the best split only gains 3 % on a single pass.
APPLY_BLOCKED_QUBITS = 24
APPLY_HIGH_QUBITS = 9
# Chebyshev recurrence step: two passes from this many qubits, the pass of the low
# bits doing this many. That pass also carries the accumulator there and is bound by
# DRAM bandwidth, so that the best split follows the reach of the cache in the low
# bits instead: 18 is within 1 % of the best for 24, 26 and 28 qubits, and gains 9 %
# on a single pass with 23.
STEP_BLOCKED_QUBITS = 23
STEP_LOW_QUBITS = 18


def _high_qubits(nqubits: int, recurrence: bool) -> int:
    """
    Number h of leading qubits left to a pass of their own (see "Cache blocking" in
    the module docstring), for out = s·(H x) or for the Chebyshev recurrence step;
    0 for a single pass. The other pass must cover whole blocks: N - h ≥ log2(block).
    """
    if recurrence:
        if nqubits < STEP_BLOCKED_QUBITS:
            return 0
        return min(nqubits - STEP_LOW_QUBITS, MAX_HIGH_QUBITS)
    return APPLY_HIGH_QUBITS if nqubits >= APPLY_BLOCKED_QUBITS else 0


def _block(nqubits: int) -> int:
    """
    Number of basis states per program, with one thread for each: as many as a CUDA
    block allows, or the whole state when it is smaller than that.

    The neighbours x[k ^ bit_n] within the block of k were loaded by the same program,
    so they are found in the L1 cache of its SM, while those in other blocks go to
    the L2 cache, whose throughput bounds the kernel. A large block thus saves L2
    traffic: 1024 states cover the 10 lowest bits.
    """
    return min(MAX_BLOCK, 1 << nqubits)


def _warps(block: int) -> int:
    """Warps of a program of `block` states: 32 threads each, one thread per state."""
    return max(1, block // 32)


if triton is not None:  # noqa: C901 (the compile-time branches of the kernels)

    # Triton kernels cannot be type-annotated in a way mypy understands.
    @triton.jit
    def _offsets(BLOCK: tl.constexpr, WIDE: tl.constexpr):  # type: ignore[no-untyped-def]
        """
        Triton sees an entire block of cuda threads as a single vectorized program.
        This returns a vector of all the indices in out handled by each thread
        in the block.
        """
        pid = tl.program_id(0)
        if WIDE:
            pid = pid.to(tl.int64)  # this triggers if n_qubits >= WIDE_QUBITS
        return pid * BLOCK + tl.arange(0, BLOCK)  # blockIdx.x * blockDim.x + threadIdx.x

    @triton.jit
    def _high_pass_offsets(  # type: ignore[no-untyped-def]
        NQUBITS: tl.constexpr, HIGH: tl.constexpr, WIDE: tl.constexpr, BLOCK: tl.constexpr
    ):
        """
        As `_offsets`, for the second pass of the cache-blocked `_apply_kernel`: the
        HIGH low bits of the program id become the HIGH leading bits of the index, so
        that 2^HIGH consecutive programs handle the blocks that only differ in those
        bits. E.g. for HIGH = 2, with the state drawn as 4 rows of C blocks:

            program id:   0   4   8  ...        instead of     0    1    2  ...
                          1   5   9  ...        (`_offsets`)   C   C+1  C+2 ...
                          2   6  10  ...                      2C  2C+1 2C+2 ...
                          3   7  11  ...                      3C  3C+1 3C+2 ...
        """
        pid = tl.program_id(0)
        if WIDE:
            pid = pid.to(tl.int64)
        row = pid & ((1 << HIGH) - 1)  # value of the HIGH leading bits
        column = pid >> HIGH  # block within the row
        return row * (1 << (NQUBITS - HIGH)) + column * BLOCK + tl.arange(0, BLOCK)

    @triton.jit
    def _diagonal_kernel(  # type: ignore[no-untyped-def]
        interaction_ptr,
        tab_ptr,
        out_ptr,
        NQUBITS: tl.constexpr,
        NOISE: tl.constexpr,
        WIDE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """
        out = interaction + ∑ₙ d_b(n), with d_b(n) the (re, im) pair at tab[8n + 2b]
        for b = bit_n(k). out is real, or interleaved complex when NOISE.

        Args:
            interaction_ptr: pointer to the interaction part of the diagonal
            tab_ptr: pointer to a tensor packing the hamiltonian parameters
            out_ptr: pointer to the output vector
        """
        offs = _offsets(BLOCK, WIDE)  # indices of out this program works on

        # load the corresponding interaction terms in registers
        dr = tl.load(interaction_ptr + offs)  # load the corresponding interaction terms
        di = tl.zeros_like(dr)  # removed by jit compiler if NOISE=False

        # for qubit n, add the diagonal part of H corresponding to that qubit
        for n in tl.static_range(NQUBITS):  # static range loops are unrolled
            # which element of the 2x2 matrix to load depends on the sign of bit n
            # compute this sign for each index in the block using the offs vector
            bit = (offs & (1 << (NQUBITS - 1 - n))) != 0

            # add the delta term to the interaction
            dr += tl.where(bit, tl.load(tab_ptr + 8 * n + 2), tl.load(tab_ptr + 8 * n))
            if NOISE:  # only add the imaginary part if there is noise
                di += tl.where(
                    bit, tl.load(tab_ptr + 8 * n + 3), tl.load(tab_ptr + 8 * n + 1)
                )
        if NOISE:  # output is imaginary, pack the results and store
            pair = tl.arange(0, 2)
            tl.store(out_ptr + 2 * offs[:, None] + pair[None, :], tl.join(dr, di))
        else:  # output is real, simply store the result
            tl.store(out_ptr + offs, dr)

    @triton.jit
    def _apply_kernel(  # type: ignore[no-untyped-def]
        x_ptr,
        out_ptr,
        diag_ptr,
        tab_ptr,
        s_ptr,
        acc_ptr,
        c_ptr,
        NQUBITS: tl.constexpr,
        FIRST: tl.constexpr,
        STOP: tl.constexpr,
        COLUMNS: tl.constexpr,
        DIAG: tl.constexpr,
        PREV: tl.constexpr,
        ACC: tl.constexpr,
        COMPLEX: tl.constexpr,
        NOISE: tl.constexpr,
        WIDE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """
        One pass of out = s·(H x), with the complex scalar s read from s_ptr (float64
        pair), or of the Chebyshev recurrence out = s·(H x) - out, acc += c·out.
        H is defined indirectly by diag_ptr and tab_ptr

        A pass computes r = s·(H' x), H' being the single-qubit terms of the qubits
        FIRST ≤ n < STOP (n = 0 is the leading bit), plus the diagonal with DIAG. The
        passes of a call must cover each qubit and the diagonal once: a single one
        with FIRST = 0 and STOP = NQUBITS, or two, see "Cache blocking" in the module
        docstring. With COLUMNS = h > 0, the blocks are visited in the order of
        `_high_pass_offsets` for the h leading bits. Then:
        - PREV = 0: out = r (first pass of out = s·(H x));
        - PREV = 1: out += r (later pass);
        - PREV = -1: out = r - out (first pass of the recurrence, out holding the
          term before the previous one);
        - ACC: also acc += c·out with the new out (last pass of the recurrence), c
          being read from c_ptr like s. acc_ptr and c_ptr are not read otherwise.

        Complex tensors are passed as interleaved float64
        (i.e. of shape (...,2) where the last index represents real and imag part)
        and read as [BLOCK, 2] blocks, so each amplitude is one 128-bit load.
        diag: full diagonal of H from `_diagonal_kernel`, complex only when NOISE.
        tab: 8 float64 per qubit n, (d0, d1, f0, f1) as (re, im) pairs: f_b multiplies
            x[k ^ bit_n] when bit_n(k) = b. Without COMPLEX, f0 = f1 is real.

        Args:
            x_ptr: pointer to the data for the state vector
            out_ptr: pointer to the output vector
            diag_ptr: pointer to the diagonal of the hamiltonian
            tab_ptr: pointer to a tensor packing the hamiltonian parameters
            s_ptr: pointer to the number s from the formula above
            acc_ptr: pointer to the accumulator of the recurrence
            c_ptr: pointer to the number c from the formula above
        """
        pair = tl.arange(0, 2)  # for indexing real and imaginary parts

        # the indices of out this program operates on
        if COLUMNS > 0:
            offs = _high_pass_offsets(NQUBITS, COLUMNS, WIDE, BLOCK)
        else:
            offs = _offsets(BLOCK, WIDE)

        if not DIAG:  # the diagonal is applied by the other pass
            hr = tl.zeros([BLOCK], dtype=tl.float64)
            hi = tl.zeros([BLOCK], dtype=tl.float64)
        else:
            # load the size BLOCK subvector of the state needed by this program for
            # applying the diagonal of H. The real and imaginary parts are loaded
            # separately by loading as a tensor of pairs, and then splitting on the
            # final index.
            xr, xi = tl.split(tl.load(x_ptr + 2 * offs[:, None] + pair[None, :]))

            # apply the diagonal to x, store in a register h
            if NOISE:  # diagonal is imaginary, so handle both real and imag parts
                dr, di = tl.split(tl.load(diag_ptr + 2 * offs[:, None] + pair[None, :]))
                hr = dr * xr - di * xi
                hi = dr * xi + di * xr
            else:  # diag is real. The branch is chosen at compile time by the jit
                d = tl.load(diag_ptr + offs)
                hr = d * xr
                hi = d * xi

        # this does all the index_add_ operations from RydbergHamiltonian.__mul__
        # the loop is executed on the device, leading to speedup
        # for qubit n, it applies the corresponding single-qubit term in H
        for n in tl.static_range(FIRST, STOP):
            # x[j] ends up in out[offs] under the action of the n-th term
            mask = 1 << (NQUBITS - 1 - n)
            j = offs ^ mask

            # load the real and imag part of x[j] separately
            yr, yi = tl.split(tl.load(x_ptr + 2 * j[:, None] + pair[None, :]))
            if COMPLEX:  # omega complex, handle real and imag parts separately
                # which element of the 2x2 matrix to load depends on the sign of bit n
                # compute this sign for each index in the block using the offs vector
                bit = (offs & mask) != 0

                # load the real and imaginary part, conditional on the sign
                fr = tl.where(
                    bit, tl.load(tab_ptr + 8 * n + 6), tl.load(tab_ptr + 8 * n + 4)
                )
                fi = tl.where(
                    bit, tl.load(tab_ptr + 8 * n + 7), tl.load(tab_ptr + 8 * n + 5)
                )

                hr += fr * yr - fi * yi  # apply the matrix element and flip the bit
                hi += fr * yi + fi * yr
            else:  # omega is real, only apply omega_n/2 X_n
                w = tl.load(tab_ptr + 8 * n + 4)  # f0_n = omega_n/2
                hr += w * yr  # scale and flip the bit, increment the register
                hi += w * yi

        # load the scalar prefactor (e.g. -1.j*dt)
        s_r = tl.load(s_ptr)
        s_i = tl.load(s_ptr + 1)

        # scale the register h with s, and store in out
        out_offs = out_ptr + 2 * offs[:, None] + pair[None, :]
        res_r = s_r * hr - s_i * hi
        res_i = s_r * hi + s_i * hr
        if PREV != 0:  # combine with what out holds
            out_r, out_i = tl.split(tl.load(out_offs))
            if PREV > 0:  # the result of the other pass
                res_r += out_r
                res_i += out_i
            else:  # the term before the previous one of the recurrence
                res_r -= out_r
                res_i -= out_i
        tl.store(out_offs, tl.join(res_r, res_i))

        if ACC:  # acc += c·out
            c_r = tl.load(c_ptr)
            c_i = tl.load(c_ptr + 1)
            acc_offs = acc_ptr + 2 * offs[:, None] + pair[None, :]
            acc_r, acc_i = tl.split(tl.load(acc_offs))
            acc_r += c_r * res_r - c_i * res_i
            acc_i += c_r * res_i + c_i * res_r
            tl.store(acc_offs, tl.join(acc_r, acc_i))

    @triton.jit
    def _add_kernel(x_ptr, y_ptr, out_ptr, BLOCK: tl.constexpr):  # type: ignore[no-untyped-def]
        """out = x + y, only used by `_kernels_work` to check that Triton works."""
        offs = _offsets(BLOCK, False)
        tl.store(out_ptr + offs, tl.load(x_ptr + offs) + tl.load(y_ptr + offs))


@functools.cache
def _kernels_work(device: torch.device) -> bool:
    """
    Whether Triton kernels compile and run correctly on `device`. Triton imports
    without a C compiler, a CUDA driver or support for the GPU architecture, and that
    only shows when a kernel is compiled and run, so do that once per device with a
    tiny kernel.
    """
    try:
        x = torch.arange(MAX_BLOCK, dtype=torch.float64, device=device)
        out = torch.empty_like(x)
        _add_kernel[(1,)](x, x, out, BLOCK=MAX_BLOCK, num_warps=_warps(MAX_BLOCK))
        if torch.equal(out, 2 * x):
            return True
        reason = "the test kernel returned wrong results"
    except Exception as e:
        reason = f"the test kernel failed: {e!r}"
    logging.getLogger("emulators").warning(
        f"Triton is installed but cannot run kernels on {device} ({reason}). "
        "The Hamiltonian is applied with torch instead of the fused kernel."
    )
    return False


def _make_diagonal(
    interaction_diag: torch.Tensor, table: torch.Tensor, noise: bool
) -> torch.Tensor:
    """
    Return the full diagonal of H for `_apply`: the real interaction part plus the
    per-qubit detuning (and noise) terms of `table`. Real, or complex128 with `noise`.
    """
    nqubits = interaction_diag.numel().bit_length() - 1
    block = _block(nqubits)
    out = torch.empty(
        interaction_diag.numel(),
        dtype=torch.complex128 if noise else torch.float64,
        device=interaction_diag.device,
    )
    _diagonal_kernel[(interaction_diag.numel() // block,)](
        interaction_diag,
        table,
        torch.view_as_real(out) if noise else out,
        NQUBITS=nqubits,
        NOISE=noise,
        WIDE=nqubits >= WIDE_QUBITS,
        BLOCK=block,
        num_warps=_warps(block),
    )
    return out


def _apply(
    x: torch.Tensor,
    diag: torch.Tensor,
    table: torch.Tensor,
    factor: torch.Tensor,
    is_complex: bool,
) -> torch.Tensor:
    """
    Return factor·(H x) for the Hamiltonian described by `diag` (from
    `_make_diagonal`) and `table`.
    `factor` is a one-element complex128 tensor on the device of `x` (a tensor rather
    than a Python number, which Triton would pass as float32).

    `table` is a 1D float64 tensor of length 8·N on the device of `x`, built by
    `FusedRydbergHamiltonian._kernel_args`. It holds four complex coefficients per
    qubit n (n = 0 is the most significant bit of the basis index), each stored as
    (real, imaginary):

        index        coefficient                            used
        8n, 8n+1     d0 = noise[0, 0]  (0 without noise)    diagonal, bit n = 0
        8n+2, 8n+3   d1 = -Δₙ + noise[1, 1]                 diagonal, bit n = 1
        8n+4, 8n+5   f0 = Ωₙ/2·exp(-iφₙ) + noise[0, 1]      x[k ^ bit_n], bit n of k = 0
        8n+6, 8n+7   f1 = Ωₙ/2·exp(+iφₙ) + noise[1, 0]      x[k ^ bit_n], bit n of k = 1

    Ωₙ, Δₙ and φₙ are the Rabi frequency, detuning and phase of qubit n, and `noise`
    is the 2x2 single-qubit term -½i∑ⱼLⱼ†Lⱼ (see `compute_noise_from_lindbladians`).
    f0 and f1 are the matrix elements ⟨0|H|1⟩ and ⟨1|H|0⟩ of qubit n.
    d0 and d1 are only read by `_make_diagonal`, which adds them to the interaction
    diagonal; `_apply` reads f0 and f1. Without `is_complex` (no phase, no noise),
    f0 = f1 = Ωₙ/2 is real and only index 8n+4 is read.
    """
    x = x.contiguous()
    out = torch.empty_like(x)
    _run_passes(x, out, diag, table, factor, is_complex)
    return out


def _recurrence_step(
    cur: torch.Tensor,
    prev: torch.Tensor,
    acc: torch.Tensor,
    coef: torch.Tensor,
    diag: torch.Tensor,
    table: torch.Tensor,
    factor: torch.Tensor,
    is_complex: bool,
) -> None:
    """
    One term of the Chebyshev recurrence, in place (see `chebyshev_exp`):
    prev ← factor·(H cur) - prev, then acc ← acc + coef·prev with the new prev.
    `diag`, `table` and `factor` are as in `_apply`, and `coef` is a one-element
    complex128 tensor like `factor`. `cur`, `prev` and `acc` must not overlap.
    """
    # written in place, so a contiguous copy would not do
    assert cur.is_contiguous() and prev.is_contiguous() and acc.is_contiguous()
    assert cur.shape == prev.shape == acc.shape
    _run_passes(cur, prev, diag, table, factor, is_complex, acc, coef)


def _run_passes(
    x: torch.Tensor,
    out: torch.Tensor,
    diag: torch.Tensor,
    table: torch.Tensor,
    factor: torch.Tensor,
    is_complex: bool,
    acc: torch.Tensor | None = None,
    coef: torch.Tensor | None = None,
) -> None:
    """
    Launch the pass(es) of `_apply_kernel`: out = factor·(H x) without `acc`, and
    the recurrence step out ← factor·(H x) - out, acc ← acc + coef·out with it.
    """
    assert len(x.shape) == 1
    assert x.shape == diag.shape
    nqubits = x.numel().bit_length() - 1
    assert table.shape[0] // 8 == nqubits
    noise = diag.is_complex()
    block = _block(nqubits)
    recurrence = acc is not None
    assert recurrence == (coef is not None)
    high = _high_qubits(nqubits, recurrence)
    assert high == 0 or 2 ** (nqubits - high) >= block  # that pass permutes whole blocks
    # (first qubit, stop qubit, leading bits of the column order, with the diagonal)
    passes = [(high, nqubits, 0, True)]
    if high > 0:
        # the leading bits: after the diagonal for out = s·(H x), first for the recurrence
        passes.insert(0 if recurrence else 1, (0, high, high, False))
    out_view = torch.view_as_real(out)
    factor_view = torch.view_as_real(factor)
    # placeholders without the recurrence: the kernel does not read them
    acc_view = torch.view_as_real(acc) if acc is not None else out_view
    coef_view = torch.view_as_real(coef) if coef is not None else factor_view
    for index, (first, stop, columns, with_diag) in enumerate(passes):
        _apply_kernel[(x.numel() // block,)](
            torch.view_as_real(x),  # split real and imaginary parts with a separate index
            out_view,
            torch.view_as_real(diag) if noise else diag,
            table,
            factor_view,
            acc_view,
            coef_view,
            NQUBITS=nqubits,
            FIRST=first,
            STOP=stop,
            COLUMNS=columns,
            DIAG=with_diag,
            PREV=1 if index > 0 else (-1 if recurrence else 0),
            ACC=recurrence and index == len(passes) - 1,
            COMPLEX=is_complex,
            NOISE=noise,
            WIDE=nqubits >= WIDE_QUBITS,
            BLOCK=block,
            num_warps=_warps(block),
        )


class FusedRydbergHamiltonian(RydbergHamiltonian):
    """
    `RydbergHamiltonian` applied to complex128 CUDA states by the fused kernel of
    this module, which applies the diagonal and all the single-qubit terms in a
    single pass over the state.

    Only use it where `is_available` holds for the device of the states and the
    number of qubits (`SVBackendImpl` makes that choice). The kernel is
    not recorded by autograd, so H is applied with the torch implementation of
    `RydbergHamiltonian` whenever autograd needs to record through it.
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
        super().__init__(
            omegas=omegas,
            deltas=deltas,
            phis=phis,
            interaction_matrix=interaction_matrix,
            device=device,
            noise=noise,
            interaction_diag=interaction_diag,
        )
        self._kernel_buffer: torch.Tensor | None = None
        self._kernel_diag: torch.Tensor | None = None
        self._requires_grad = any(
            t.requires_grad for t in (omegas, deltas, phis, interaction_matrix)
        )

    @staticmethod
    def is_available(device: torch.device, nqubits: int) -> bool:
        """
        Whether the fused kernel can apply H to complex128 states of `nqubits` qubits
        on `device`. The first call for a CUDA device compiles and runs a test kernel
        on it (see `_kernels_work`).
        """
        if triton is None or device.type != "cuda" or nqubits < 1:
            return False
        index = device.index if device.index is not None else torch.cuda.current_device()
        return _kernels_work(torch.device("cuda", index))

    def _use_kernel(self, requires_grad: bool = False) -> bool:
        """
        Whether the fused kernel can apply H to states that do (or do not)
        `requires_grad`, i.e. whether autograd does not need to record through H.
        Inside the custom forward and backward of `DifferentiableStateVectorEvolution`,
        grad mode is off.
        """
        return not (torch.is_grad_enabled() and (requires_grad or self._requires_grad))

    def _kernel_args(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Full diagonal of H, per-qubit coefficients of the fused kernel (see
        `_apply`) and the scalar 1, built on the device once per
        Hamiltonian.
        """
        table = self._table()
        if self._kernel_diag is None:
            self._kernel_diag = _make_diagonal(
                self.interaction_diag, table, self.noise is not None
            )
        assert self._kernel_buffer is not None  # built by _table
        return self._kernel_diag, table, self._kernel_buffer[-1:]

    def _table(self) -> torch.Tensor:
        """
        The per-qubit coefficients of the fused kernel, as a float64 view of
        `_kernel_buffer`, which is built on the device once per Hamiltonian.
        """
        if self._kernel_buffer is None:
            d0 = torch.zeros(self.nqubits, dtype=torch.complex128)
            d1 = -self.deltas.detach().cpu().to(torch.complex128)
            if self.complex:
                omegas_c = self.omegas_c.detach().cpu()
                f1, f0 = omegas_c[:, 0], omegas_c[:, 1]
            else:
                f0 = f1 = self.omegas.detach().cpu().to(torch.complex128)
            if self.noise is not None:
                noise = self.noise.detach().cpu()
                d0 += noise[0, 0]
                d1 += noise[1, 1]
            one = torch.ones(1, dtype=torch.complex128)
            buffer = torch.cat((torch.stack((d0, d1, f0, f1), dim=1).view(-1), one))
            self._kernel_buffer = buffer.to(self.interaction_diag.device)
        return torch.view_as_real(self._kernel_buffer[:-1]).reshape(-1)

    def make_op(self, factor: complex) -> Callable[[torch.Tensor], torch.Tensor]:
        """
        Return the operator x ↦ factor·(H x), e.g. -i dt H for `krylov_exp`.

        Whether to use the fused kernel is decided here, once, for vectors that do
        not require grad, and the operator must be used in the grad mode it was made
        in. That holds for every caller: `DifferentiableStateVectorEvolution` runs
        with grad mode off, and `EvolveMonteCarlo` rejects inputs that require grad.
        With the fused kernel, the factor is applied inside the kernel.
        """
        if not self._use_kernel():
            return super().make_op(factor)
        diag, table, _ = self._kernel_args()
        factor_on_device = torch.tensor(
            [factor], dtype=torch.complex128, device=self.interaction_diag.device
        )
        is_complex = self.complex
        return lambda x: _apply(x, diag, table, factor_on_device, is_complex)

    def make_chebyshev_step(self, factor: complex) -> ChebyshevStep | None:
        """
        The in-place recurrence step of `chebyshev_exp` for the operator
        `make_op(factor)`, done by the fused kernel (see `_recurrence_step`). None
        when `make_op` would not use the kernel, under the same conditions of use.
        """
        if not self._use_kernel():
            return None
        diag, table, _ = self._kernel_args()
        factor_on_device = torch.tensor(
            [factor], dtype=torch.complex128, device=self.interaction_diag.device
        )
        is_complex = self.complex
        return lambda cur, prev, acc, coef: _recurrence_step(
            cur, prev, acc, coef, diag, table, factor_on_device, is_complex
        )

    def __mul__(self, vec: torch.Tensor) -> torch.Tensor:
        """H*|ψ❭, with the fused kernel unless autograd needs to record through H."""
        if vec.dtype == torch.complex128 and self._use_kernel(vec.requires_grad):
            diag, table, one = self._kernel_args()
            return _apply(vec, diag, table, one, self.complex)
        return super().__mul__(vec)

    def spectral_bounds(
        self,
    ) -> tuple[torch.Tensor, float, float, float, float, float]:
        """
        As `RydbergHamiltonian.spectral_bounds`, but d is the diagonal the kernel
        uses (float64 without noise, complex128 with), built in a single pass by
        `_make_diagonal`. It is not cached here: `shifted` takes it over.
        """
        d = _make_diagonal(self.interaction_diag, self._table(), self.noise is not None)
        real_d = d.real if d.is_complex() else d
        return (d, *self._bounds(real_d), *self.imag_bounds())

    def shifted(
        self, shift: complex, diag: torch.Tensor | None = None
    ) -> "RydbergHamiltonian":
        """
        As `RydbergHamiltonian.shifted`: `diag`, if given, must be the diagonal d
        returned by `spectral_bounds`, and becomes the kernel diagonal of the result.
        The kernel coefficients do not depend on the shift (an imaginary shift only
        changes the noise diagonal, prebuilt in `diag`), so they are shared; `_apply`
        reads only the off-diagonal entries f0, f1 of the shared table.
        """
        shift = complex(shift)
        res = super().shifted(shift)
        if diag is not None:
            assert isinstance(res, FusedRydbergHamiltonian)
            res._kernel_diag = diag.sub_(shift if diag.is_complex() else shift.real)
            res._kernel_buffer = self._kernel_buffer
        return res
