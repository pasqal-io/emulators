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

For the low bits, whose neighbours are close enough to stay within the cache window,
program p handles block Bp of out (`_offsets`) and loops over n. It reads x at its
own block (for the diagonal, and for the bits within a block, whose neighbours were
loaded by the same program and stay in the L1 cache of its SM) and at the blocks
B(p ^ 1), B(p ^ 2), B(p ^ 4), ... for the bits above. With 3 bits per window:

               x[B0]  x[B1]  x[B2]  x[B3]  x[B4]  x[B5]  x[B6]  x[B7]
    pid 0      DRAM*  DRAM   DRAM     ·    DRAM     ·      ·      ·
    pid 1       L2    L2*      ·    DRAM     ·    DRAM     ·      ·
    pid 2       L2     ·     L2*     L2      ·      ·    DRAM     ·
    pid 3        ·    L2     L2     L2*      ·      ·      ·    DRAM
    pid 4       L2     ·      ·       ·     L2*    L2     L2      ·
    pid 5        ·    L2      ·       ·     L2     L2*     ·     L2
    ...
    pid 8      next window: B0..B7 are never read again
                                                    (* own block of the program)

Each block of x is read from DRAM once, by the first program that needs it, and
found in L2 by the others, as long as L2 holds a window of 2^(N-h) states of x
around the current block (16·2^(N-h) bytes, 4 MiB with 18 low qubits). This moves
40 bytes per index of out.
For the high qubits, for each n a block of out would read from a different cache window,
and you need DRAM accesses for each iteration. So loop as follows instead.

See the state as a matrix with a row for each value of the h leading bits. Flipping
one of them moves to another row of the same column, so the 2^h blocks of a column
(B0..B3 for h = 2) are each other's neighbours, and nothing outside the column is
needed. Consecutive programs handle the blocks of a column (`_high_pass_offsets`),
and the blocks of x they read come from:

                 x[B0]   x[B1]   x[B2]   x[B3]
    pid 4c+0       ·     DRAM    DRAM      ·       writes out[B0] (row 00)
    pid 4c+1     DRAM      ·       ·     DRAM      writes out[B1] (row 01)
    pid 4c+2      L2       ·       ·      L2       writes out[B2] (row 10)
    pid 4c+3       ·      L2      L2       ·       writes out[B3] (row 11)
    pid 4c+4     next column: column c is never read again

Each block of x is read h times: once from DRAM, then h - 1 times from L2. The
programs of a column run concurrently rather than strictly in this order, so which
read misses can vary, but the cache only has to hold one column of x: 2^h blocks of
16·BLOCK bytes, 16 MiB for h = 10 and BLOCK = 1024 (compare MAX_HIGH_QUBITS).

For large states, H is therefore applied in two passes. The first one does the
diagonal and the low bits, in the order above (`_low_pass_kernel`). The second one
adds the terms of the h leading qubits (`_high_qubits`, `_high_pass_kernel`), and
visits the blocks in a different order (`_high_pass_offsets`): seeing the state as a
matrix with a row for each value of the h leading bits, it goes column by column
instead of row by row.

Per basis state, this moves 40 + 48 bytes through DRAM (x, real diagonal and out;
then x and out twice), where a single pass moves 40 + 16*(num bits that overflow L2)

Note that how to perform the high/low split optimally does not only depend on
whether all memory reads fit in L2 per pass, although the optimum is close.
The split is obtained via detailed benchmarks on the A100, see the constants below
and the comments justifying the values.

Chebyshev recurrence:

`chebyshev_exp` computes each term as out = op(cur) - prev, acc += coef·out. As
torch operations after the kernel, the subtraction and the sum each move another 48
bytes per basis state. The kernels can do both themselves (`_recurrence_step`): they
write the new term over prev, which each thread reads before it writes, and the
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
        As `_offsets`, for `_high_pass_kernel`: the HIGH low bits of the program id
        become the HIGH leading bits of the index, so that 2^HIGH consecutive
        programs handle the blocks that only differ in those bits. E.g. for
        HIGH = 2, with the state drawn as 4 rows of C blocks:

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
    def _load_complex(ptr, offs):  # type: ignore[no-untyped-def]
        """
        Real and imaginary parts of the complex vector at ptr (interleaved float64,
        i.e. of shape (..., 2)) at the indices offs. They are loaded as a [BLOCK, 2]
        block, so each amplitude is one 128-bit load, and then split.
        """
        pair = tl.arange(0, 2)
        return tl.split(tl.load(ptr + 2 * offs[:, None] + pair[None, :]))

    @triton.jit
    def _store_complex(ptr, offs, re, im):  # type: ignore[no-untyped-def]
        """Store re + i·im at the indices offs, the inverse of `_load_complex`."""
        pair = tl.arange(0, 2)
        tl.store(ptr + 2 * offs[:, None] + pair[None, :], tl.join(re, im))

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
        # in a block of states (R, 2ᴺ), the coefficients of this program's row: a
        # program never straddles two rows, as BLOCK ≤ 2ᴺ (`_block`)
        tab_ptr += (tl.program_id(0) // ((1 << NQUBITS) // BLOCK)) * (8 * NQUBITS)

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
            _store_complex(out_ptr, offs, dr, di)
        else:  # output is real, simply store the result
            tl.store(out_ptr + offs, dr)

    @triton.jit
    def _add_flip_terms(  # type: ignore[no-untyped-def]
        x_ptr,
        tab_ptr,
        offs,
        hr,
        hi,
        NQUBITS: tl.constexpr,
        FIRST: tl.constexpr,
        STOP: tl.constexpr,
        COMPLEX: tl.constexpr,
    ):
        """
        Return h + ∑ₙ f_b(n)·x[offs ^ bit_n] over the qubits FIRST ≤ n < STOP (n = 0
        is the leading bit), with b = bit_n(offs) and f_b(n) read from tab (see
        `_apply`). This does a part of all the index_add_ operations of
        `RydbergHamiltonian.__mul__` in a loop on the device. The part it does is
        those addresses in offs.
        """
        for n in tl.static_range(FIRST, STOP):
            # x[j] ends up in out[offs] under the action of the n-th term
            mask = 1 << (NQUBITS - 1 - n)
            yr, yi = _load_complex(x_ptr, offs ^ mask)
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
        return hr, hi

    @triton.jit
    def _store_scaled(  # type: ignore[no-untyped-def]
        out_ptr, offs, hr, hi, s_ptr, OUT_SIGN: tl.constexpr
    ):
        """
        Store r = s·h in out, with the complex scalar s read from s_ptr (float64
        pair), combined with what out holds according to OUT_SIGN:
        - 0: out = r (out is not read);
        - 1: out = r + out (the result of the other pass);
        - -1: out = r - out (the term before the previous one of the recurrence).
        Return the stored value.
        """
        s_r = tl.load(s_ptr)
        s_i = tl.load(s_ptr + 1)
        res_r = s_r * hr - s_i * hi
        res_i = s_r * hi + s_i * hr
        if OUT_SIGN != 0:
            out_r, out_i = _load_complex(out_ptr, offs)
            if OUT_SIGN > 0:
                res_r += out_r
                res_i += out_i
            else:
                res_r -= out_r
                res_i -= out_i
        _store_complex(out_ptr, offs, res_r, res_i)
        return res_r, res_i

    @triton.jit
    def _low_pass_kernel(  # type: ignore[no-untyped-def]
        x_ptr,
        out_ptr,
        diag_ptr,
        tab_ptr,
        s_ptr,
        acc_ptr,
        c_ptr,
        NQUBITS: tl.constexpr,
        FIRST: tl.constexpr,
        OUT_SIGN: tl.constexpr,
        ACC: tl.constexpr,
        COMPLEX: tl.constexpr,
        NOISE: tl.constexpr,
        WIDE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """
        The pass of the diagonal and of the qubits FIRST ≤ n < NQUBITS, the low
        bits (all of them for a single pass, see "Cache blocking" in the module
        docstring), with the blocks in the order of `_offsets`: r = s·(H' x), stored
        in out as set by OUT_SIGN (see `_store_scaled`). With ACC, also
        acc += c·out with the new out (last pass of the Chebyshev recurrence), c
        being read from c_ptr like s; acc_ptr and c_ptr are not read otherwise.

        Complex tensors are passed as interleaved float64 (see `_load_complex`).
        diag: full diagonal of H from `_diagonal_kernel`, complex only when NOISE.
        tab: 8 float64 per qubit n, (d0, d1, f0, f1) as (re, im) pairs: f_b multiplies
            x[k ^ bit_n] when bit_n(k) = b. Without COMPLEX, f0 = f1 is real.

        Args:
            x_ptr: pointer to the data for the state vector
            out_ptr: pointer to the output vector
            diag_ptr: pointer to the diagonal of the hamiltonian
            tab_ptr: pointer to a tensor packing the hamiltonian parameters
            s_ptr: pointer to the scalar s
            acc_ptr: pointer to the accumulator of the recurrence
            c_ptr: pointer to the scalar c
        """
        offs = _offsets(BLOCK, WIDE)  # the indices of out this program operates on
        # in a block of states (R, 2ᴺ), the coefficients of this program's row: a
        # program never straddles two rows, as BLOCK ≤ 2ᴺ (`_block`)
        tab_ptr += (tl.program_id(0) // ((1 << NQUBITS) // BLOCK)) * (8 * NQUBITS)

        # apply the diagonal to the block of x of this program
        xr, xi = _load_complex(x_ptr, offs)
        if NOISE:  # diagonal is complex, so handle both real and imag parts
            dr, di = _load_complex(diag_ptr, offs)
            hr = dr * xr - di * xi
            hi = dr * xi + di * xr
        else:  # diag is real. The branch is chosen at compile time by the jit
            d = tl.load(diag_ptr + offs)
            hr = d * xr
            hi = d * xi

        hr, hi = _add_flip_terms(
            x_ptr, tab_ptr, offs, hr, hi, NQUBITS, FIRST, NQUBITS, COMPLEX
        )
        res_r, res_i = _store_scaled(out_ptr, offs, hr, hi, s_ptr, OUT_SIGN)

        if ACC:  # acc += c·out
            c_r = tl.load(c_ptr)
            c_i = tl.load(c_ptr + 1)
            acc_r, acc_i = _load_complex(acc_ptr, offs)
            acc_r += c_r * res_r - c_i * res_i
            acc_i += c_r * res_i + c_i * res_r
            _store_complex(acc_ptr, offs, acc_r, acc_i)

    @triton.jit
    def _high_pass_kernel(  # type: ignore[no-untyped-def]
        x_ptr,
        out_ptr,
        tab_ptr,
        s_ptr,
        NQUBITS: tl.constexpr,
        HIGH: tl.constexpr,
        OUT_SIGN: tl.constexpr,
        COMPLEX: tl.constexpr,
        WIDE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """
        The pass of the HIGH leading qubits 0 ≤ n < HIGH, when they are left to a
        pass of their own (see "Cache blocking" in the module docstring), with the
        blocks in the order of `_high_pass_offsets`: r = s·(H' x), stored in out as
        set by OUT_SIGN (see `_store_scaled`). Arguments as in `_low_pass_kernel`.
        """
        offs = _high_pass_offsets(NQUBITS, HIGH, WIDE, BLOCK)
        hr = tl.zeros([BLOCK], dtype=tl.float64)
        hi = tl.zeros([BLOCK], dtype=tl.float64)
        hr, hi = _add_flip_terms(x_ptr, tab_ptr, offs, hr, hi, NQUBITS, 0, HIGH, COMPLEX)
        _store_scaled(out_ptr, offs, hr, hi, s_ptr, OUT_SIGN)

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
    nqubits = interaction_diag.shape[-1].bit_length() - 1
    block = _block(nqubits)
    out = torch.empty(
        interaction_diag.shape,
        dtype=torch.complex128 if noise else torch.float64,
        device=interaction_diag.device,
    )
    _diagonal_kernel[(interaction_diag.numel() // block,)](
        interaction_diag,
        table,
        torch.view_as_real(out) if noise else out,
        NQUBITS=nqubits,
        NOISE=noise,
        WIDE=interaction_diag.numel() >= 1 << WIDE_QUBITS,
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

    `table` is a 1D float64 tensor of length 8·N (8·R·N for a block of R states
    (R, 2ᴺ), row after row) on the device of `x`, built by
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
    nqubits = _nqubits(x, diag, table)
    # a block of states always takes a single pass: `_high_pass_offsets` orders the
    # programs of one state
    high = _high_qubits(nqubits, False) if x.dim() == 1 else 0
    _low_pass(x, out, diag, table, factor, is_complex, first=high, out_sign=0)
    if high > 0:  # the leading bits, added to the result of the low pass
        _high_pass(x, out, table, factor, is_complex, high, out_sign=1)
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
    assert cur.shape == prev.shape == acc.shape and cur.dim() == 1
    high = _high_qubits(_nqubits(cur, diag, table), True)
    # the leading bits first, so that the low pass carries the accumulator (see
    # "Chebyshev recurrence" in the module docstring)
    if high > 0:
        _high_pass(cur, prev, table, factor, is_complex, high, out_sign=-1)
    _low_pass(
        cur,
        prev,
        diag,
        table,
        factor,
        is_complex,
        first=high,
        out_sign=1 if high > 0 else -1,
        acc=acc,
        coef=coef,
    )


def _nqubits(x: torch.Tensor, diag: torch.Tensor, table: torch.Tensor) -> int:
    """Number of qubits of the state `x`, checking that `diag` and `table` match."""
    assert x.shape == diag.shape
    nqubits = x.shape[-1].bit_length() - 1
    assert table.shape[0] == 8 * nqubits * (x.numel() >> nqubits)
    return nqubits


def _low_pass(
    x: torch.Tensor,
    out: torch.Tensor,
    diag: torch.Tensor,
    table: torch.Tensor,
    factor: torch.Tensor,
    is_complex: bool,
    first: int,
    out_sign: int,
    acc: torch.Tensor | None = None,
    coef: torch.Tensor | None = None,
) -> None:
    """
    Launch `_low_pass_kernel`: the diagonal and the qubits first ≤ n < N, combined
    with out as set by `out_sign`; with `acc`, also acc ← acc + coef·out.
    """
    nqubits = x.shape[-1].bit_length() - 1
    block = _block(nqubits)
    noise = diag.is_complex()
    out_view = torch.view_as_real(out)
    factor_view = torch.view_as_real(factor)
    _low_pass_kernel[(x.numel() // block,)](
        torch.view_as_real(x),  # split real and imaginary parts with a separate index
        out_view,
        torch.view_as_real(diag) if noise else diag,
        table,
        factor_view,
        # placeholders without the recurrence: the kernel does not read them
        torch.view_as_real(acc) if acc is not None else out_view,
        torch.view_as_real(coef) if coef is not None else factor_view,
        NQUBITS=nqubits,
        FIRST=first,
        OUT_SIGN=out_sign,
        ACC=acc is not None,
        COMPLEX=is_complex,
        NOISE=noise,
        WIDE=x.numel() >= 1 << WIDE_QUBITS,
        BLOCK=block,
        num_warps=_warps(block),
    )


def _high_pass(
    x: torch.Tensor,
    out: torch.Tensor,
    table: torch.Tensor,
    factor: torch.Tensor,
    is_complex: bool,
    high: int,
    out_sign: int,
) -> None:
    """
    Launch `_high_pass_kernel`: the `high` leading qubits, combined with out as set
    by `out_sign`.
    """
    nqubits = x.numel().bit_length() - 1
    block = _block(nqubits)
    assert 2 ** (nqubits - high) >= block  # the pass permutes whole blocks
    _high_pass_kernel[(x.numel() // block,)](
        torch.view_as_real(x),
        torch.view_as_real(out),
        table,
        torch.view_as_real(factor),
        NQUBITS=nqubits,
        HIGH=high,
        OUT_SIGN=out_sign,
        COMPLEX=is_complex,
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
            d1 = -self.deltas.detach().cpu().to(torch.complex128)
            d0 = torch.zeros_like(d1)
            if self.complex:
                omegas_c = self.omegas_c.detach().cpu()
                f1, f0 = omegas_c[..., 0], omegas_c[..., 1]
            else:
                f0 = f1 = self.omegas.detach().cpu().to(torch.complex128)
            if self.noise is not None:
                noise = self.noise.detach().cpu()
                d0 += noise[0, 0]
                d1 += noise[1, 1]
            one = torch.ones(1, dtype=torch.complex128)
            buffer = torch.cat((torch.stack((d0, d1, f0, f1), dim=-1).view(-1), one))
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
        when `make_op` would not use the kernel, under the same conditions of use, and
        for a block of states, whose rows may each have their own weight.
        """
        if not self._use_kernel() or self.omegas.dim() > 1:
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
