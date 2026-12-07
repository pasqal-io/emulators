from collections import Counter
import random
import numpy as np
import torch
import os
import logging
import sys
from pathlib import Path
from pulser.backend.state import State

unix_like = os.name != "nt"
if unix_like:
    from resource import RUSAGE_SELF, getrusage


def init_logging(log_level: int, log_file: Path | None) -> logging.Logger:
    """Create and return a configured logger for the emulators package.

    This configures a logger named "emulators" and ensures it does not
    propagate messages to ancestor loggers. Any existing handlers attached to
    this logger are removed before the new handler is added.

    Behavior
    - If `log_file` is None, a StreamHandler writing to stdout is used.
    - If `log_file` is a Path, a FileHandler is created (mode='w'), which
      overwrites the file on each call.
    - The handler's level is set to `log_level` and uses a simple
      "%(message)s" formatter.

    Args:
        log_level (int): Logging level (e.g. logging.INFO).
        log_file (Path | None): Path to a log file, or None to log to stdout.

    Returns:
        logging.Logger: The configured logger instance named "emulators".
    """
    logger = logging.getLogger("emulators")
    logger.propagate = False
    logger.setLevel(logging.DEBUG)

    handler: logging.Handler
    if log_file is None:
        handler = logging.StreamHandler(sys.stdout)
    else:
        handler = logging.FileHandler(log_file, mode="w")

    handler.setLevel(log_level)
    handler.setFormatter(logging.Formatter("%(message)s"))
    for h in logger.handlers:
        logger.removeHandler(h)
    logger.addHandler(handler)
    return logger


def deallocate_tensor(t: torch.Tensor) -> None:
    """
    Free the memory used by a tensor. This is done regardless of the
    memory management done by Python: it is a forced deallocation
    that ignores the current reference count of the Tensor object.

    It is useful when you want to free memory that is no longer used
    inside a function but that memory is also owned by a variable
    in the outer scope, making it impossible to free it otherwise.

    After calling that function, the Tensor object
    should no longer be used.

    To work properly with e.g. tensordot but also user-created views,
    and since every view of a tensor owns the tensor's storage independently,
    it has to change the storage of the base AND every view referring to the base.
    However, it is not possible to access the views from the base, so
    if there are extra inaccessible views, it will raise an exception.
    """
    if (t._base is None and t._use_count() > 1) or (  # type: ignore[attr-defined]
        t._base is not None and t._base._use_count() > 2  # type: ignore[attr-defined]
    ):
        raise RuntimeError("Cannot deallocate tensor")

    replacement_storage = torch.zeros(0, dtype=t.dtype, device=t.device).untyped_storage()

    t.resize_(0)
    t.set_(source=replacement_storage)

    if t._base is not None:
        t._base.resize_(0)
        t._base.set_(source=replacement_storage)


def get_max_rss_cpu() -> float:
    if unix_like:
        # ru_maxrss is in bytes on macOS and in kilobytes on Linux
        scale = 1e-6 if sys.platform == "darwin" else 1e-3
        return getrusage(RUSAGE_SELF).ru_maxrss * scale
    else:
        return 0.0


def available_memory(device: torch.device) -> int | None:
    """
    Bytes that can currently be allocated on `device`, or None if unknown.

    On CUDA this is the free device memory plus what torch's caching allocator
    holds in reserve, so it accounts for blocks already cached by this process. On
    CPU it is Linux's MemAvailable, which counts reclaimable page cache as free,
    unlike the free-page count sysconf reports; other platforms return None.
    """
    if device.type == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
        cached = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
        return int(free + cached)
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def get_max_rss_gpu() -> float:
    max_mem_per_device = (
        torch.cuda.max_memory_allocated(device) * 1e-6
        for device in range(torch.cuda.device_count())
    )
    return max(max_mem_per_device)


def readout_with_error(c: str, *, p_false_pos: float, p_false_neg: float) -> str:
    # p_false_pos = false positive, p_false_neg = false negative
    r = random.random()
    if c == "0" and r < p_false_pos:
        return "1"

    if c == "1" and r < p_false_neg:
        return "0"

    return c


def apply_measurement_errors(
    bitstrings: Counter[str], *, p_false_pos: float, p_false_neg: float
) -> Counter[str]:
    """
    Given a bag of sampled bitstrings, returns another bag of bitstrings
    sampled with readout/measurement errors.

        p_false_pos: probability of false positive
        p_false_neg: probability of false negative
    """

    result: Counter[str] = Counter()
    for bitstring, count in bitstrings.items():
        for _ in range(count):
            bitstring_with_error = "".join(
                readout_with_error(c, p_false_pos=p_false_pos, p_false_neg=p_false_neg)
                for c in bitstring
            )

            result[bitstring_with_error] += 1

    return result


def basis_state_from_index(state: State, index: int) -> str:
    """
    Same as pulser's State.get_basis_state_from_index, but for the emulators'
    numerical representation, which stores the "one" state at index 1 and "x"
    at index 2, whatever the order of state.eigenstates (e.g. g, r, x).
    """
    if index < 0:
        raise ValueError(f"'index' must be a non-negative integer; got {index} instead.")
    one = state.infer_one_state()
    labels = [e for e in state.eigenstates if e not in (one, "x")] + [one, "x"]
    return "".join(
        labels[int(digit)]
        for digit in np.base_repr(index, base=state.qudit_dim).zfill(state.n_qudits)
    )
