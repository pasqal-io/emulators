import pytest
import re
import logging
import torch
import pulser
import numpy as np
from emu_mps.mps_config import MPSConfig, MPS
from emu_base import DEVICE_COUNT
from pulser.backend.config import EmulationConfig
from pulser.backend import BitStrings, Expectation, Fidelity, StateResult
from emu_mps.observables import EntanglementEntropy
import json

# copypaste mps_config.py specific attributes
# attributes from MPSConfig._expected_kwargs
# Arguments are arbitrary just to be != default, no deep meaning behind
mps_params = {
    "dt": 1,
    "precision": 1e-2,
    "max_bond_dim": 10,
    "max_krylov_dim": 15,
    "extra_krylov_tolerance": 1e-1,
    "gpu": False,
    "interaction_cutoff": 1.1,
    "log_level": logging.ERROR,
    "log_file": None,
    "autosave_prefix": "my_file",
    "autosave_dt": 15,
}


def test_unsupported_noise() -> None:
    MPSConfig(
        noise_model=pulser.noise_model.NoiseModel(
            samples_per_run=1,  # TODO: connect this with MCarlo or ignored
            state_prep_error=0.1,
            p_false_pos=0.1,
            p_false_neg=0.15,
            laser_waist=5,
            amp_sigma=0.1,
            temperature=10.0,
            with_leakage=True,
            eff_noise_rates=(0.1,),
            eff_noise_opers=(torch.randn(3, 3, dtype=torch.float64),),
            hyperfine_dephasing_rate=1.5,
        )
    )


def test_default_config_repr() -> None:
    default_config = MPSConfig()
    config_str = default_config.to_abstract_repr()

    deserialized_config = MPSConfig.from_abstract_repr(config_str)

    for attr, _ in mps_params.items():
        assert getattr(deserialized_config, attr) == getattr(
            default_config, attr
        ), f"{attr} mismatch"


@pytest.mark.parametrize(
    "config_var",
    [
        (EmulationConfig),
        (MPSConfig),
    ],
)
def test_config_repr(config_var: EmulationConfig | MPSConfig) -> None:
    # This test is required for the cloud workflow
    observables = [BitStrings(evaluation_times=[1.0])]  # to avoid waring
    default_config = config_var(
        **mps_params,
        observables=observables,
    )

    config_str = default_config.to_abstract_repr()
    deserialized_config = MPSConfig.from_abstract_repr(config_str)

    for attr, val in mps_params.items():
        assert getattr(deserialized_config, attr) == getattr(
            default_config, attr
        ), f"{attr} mismatch"
        assert getattr(deserialized_config, attr) == val, f"{attr} != {val} mismatch"


def test_default_constructors_for_all_config() -> None:
    # MPSConfig
    msg = (
        "'MPSConfig' received unexpected keyword arguments: "
        "{'blabla'}; only the following keyword arguments "
        "are expected:"
    )
    # re.escape() avoid interpreting message symbols "{}"", "()","."" as regex
    with pytest.raises(ValueError, match="^" + re.escape(msg)):
        MPSConfig(blabla=10)


def test_optimize_qubit_ordering_unsupported_observables(capsys) -> None:
    eval_times = [1.0]
    state_res = StateResult(evaluation_times=eval_times)
    entr = EntanglementEntropy(mps_site=0, evaluation_times=eval_times)

    config = MPSConfig(
        optimize_qubit_ordering=True,
    )

    out, _ = capsys.readouterr()

    assert "using `optimize_qubit_ordering = False` instead." not in out
    assert config.optimize_qubit_ordering

    config = MPSConfig(
        observables=[state_res, entr],
        optimize_qubit_ordering=True,
    )

    out, _ = capsys.readouterr()
    assert "using `optimize_qubit_ordering = False` instead." in out
    assert not config.optimize_qubit_ordering


def test_serialization_with_state():
    natoms = 2
    reg = pulser.Register.rectangle(1, natoms, spacing=8.0, prefix="q")

    seq = pulser.Sequence(reg, pulser.MockDevice)
    seq.declare_channel("ch0", "rydberg_global")
    duration = 500
    pulse = pulser.Pulse.ConstantPulse(duration, 4 * np.pi, 0.0, 0.0)
    seq.add(pulse, "ch0")
    basis = ["r", "g"]
    amp_full = {"g" * natoms: (0.7071 + 0.0j), "r" * natoms: (0.7071 + 0.0j)}
    state = MPS.from_state_amplitudes(eigenstates=("r", "g"), amplitudes=amp_full)

    config = MPSConfig(initial_state=state)

    config_str = config.to_abstract_repr()
    my_config = json.loads(config_str)

    assert my_config["initial_state"]["eigenstates"] == basis
    assert my_config["initial_state"]["amplitudes"] == amp_full


def test_krylov_tolerance_auto_adjustment(capsys) -> None:
    # Test case where product is below threshold - should auto-adjust
    precision = 1e-10
    extra_krylov_tolerance = 1e-3  # product would be 1e-13 < 1e-12

    config = MPSConfig(
        precision=precision,
        extra_krylov_tolerance=extra_krylov_tolerance,
    )

    out, _ = capsys.readouterr()

    # Check warning was issued
    assert "Automatically adjusting extra_krylov_tolerance" in out

    # Check value was adjusted to maintain product >= 1e-12
    assert config.extra_krylov_tolerance == 1e-12 / precision
    assert config.precision * config.extra_krylov_tolerance >= 1e-12


def test_krylov_tolerance_no_adjustment(capsys) -> None:
    # Test case where product is above threshold - no adjustment needed
    precision = 1e-5
    extra_krylov_tolerance = 1e-3  # product is 1e-8 > 1e-12

    config = MPSConfig(
        precision=precision,
        extra_krylov_tolerance=extra_krylov_tolerance,
    )

    out, _ = capsys.readouterr()

    # Check no warning was issued
    assert "Automatically adjusting extra_krylov_tolerance" not in out

    # Check value was not changed
    assert config.extra_krylov_tolerance == extra_krylov_tolerance


def test_default_MPSConfig_ctr() -> None:
    mps_config = MPSConfig()
    assert len(mps_config.observables) == 0
    assert len(mps_config.callbacks) == 0


def test_num_gpus_deprecated() -> None:
    with pytest.raises(ValueError) as e:
        MPSConfig(num_gpus_to_use=2, gpu=True)
    assert e.match("Cannot specify both num_gpus_to_use and gpu")
    with pytest.warns(
        DeprecationWarning,
        match="num_gpus_to_use is deprecated, please use the gpu flag instead.",
    ):
        MPSConfig(num_gpus_to_use=1)


@pytest.mark.parametrize("num_gpus_to_use, expected_gpu", [(0, False), (1, True)])
def test_num_gpus_to_use_sets_gpu(num_gpus_to_use: int, expected_gpu: bool) -> None:
    with pytest.warns(DeprecationWarning):
        config = MPSConfig(num_gpus_to_use=num_gpus_to_use)
    assert config.gpu is expected_gpu


def test_observable_tensors_moved_to_config_device():
    """Observables create their tensors on cpu, the config has to move them
    to the device the simulation runs on."""
    operator = MPSConfig.operator_type.from_operator_repr(
        eigenstates=("r", "g"), n_qudits=2, operations=[(1.0, [({"rr": 1.0}, [0])])]
    )
    state = MPSConfig.state_type.from_state_amplitudes(
        eigenstates=("r", "g"), amplitudes={"rr": 1.0}
    )
    config = MPSConfig(
        observables=[Expectation(operator), Fidelity(state)],
        gpu=False,
    )

    expectation, fidelity = config.observables
    assert all(f.device.type == "cpu" for f in expectation.operator.factors)
    assert all(f.device.type == "cpu" for f in fidelity.state.factors)

    config = MPSConfig(
        observables=[Expectation(operator), Fidelity(state)],
        gpu=True,
    )
    device = "cuda" if DEVICE_COUNT > 0 else "cpu"

    expectation, fidelity = config.observables
    assert all(f.device.type == device for f in expectation.operator.factors)
    assert all(f.device.type == device for f in fidelity.state.factors)
    assert fidelity.state.n_operator.device.type == device

    # the objects given by the user are left alone
    assert all(f.device.type == "cpu" for f in operator.factors)
    assert all(f.device.type == "cpu" for f in state.factors)
