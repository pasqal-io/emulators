import logging
import math
import random
import time
from collections import Counter
from typing import Any
from unittest.mock import ANY, MagicMock, PropertyMock, patch

import numpy as np
import pulser
import pytest
import torch
from pytest import approx

import emu_mps
from emu_mps import (
    MPS,
    MPO,
    BitStrings,
    Fidelity,
    MPSBackend,
    MPSConfig,
    StateResult,
    Occupation,
    Energy,
    EnergyVariance,
    EnergySecondMoment,
    CorrelationMatrix,
    Expectation,
)

import pulser.noise_model
from pulser.backend import Results

from emu_base import DEVICE_COUNT, SequenceData, HamiltonianType
from emu_mps.mps_backend_impl import MPSBackendImpl
from emu_mps.solver import Solver
from emu_mps.solver_utils import right_baths
from test.utils_testing import (
    pulser_afm_sequence_grid,
    pulser_afm_sequence_ring,
    pulser_XY_sequence_slm_mask,
    cpu_multinomial_wrapper,
    pulser_constant_2pi_pulse_sequence,
)

seed = 1337
device = "cpu"  # "cuda"
dtype = torch.complex128


def create_antiferromagnetic_mps(num_qubits: int, parity: int = 0):
    str = ""
    for i in range(num_qubits):
        if (i + parity) % 2:
            str += "g"
        else:
            str += "r"
    amplitudes = {str: 1.0}
    return MPS.from_state_amplitudes(eigenstates=["r", "g"], amplitudes=amplitudes)


def simulate(
    seq: pulser.Sequence,
    *,
    dt: float = 100.0,
    noise_model: Any | None = None,
    state_prep_error: float = 0,
    p_false_pos: float = 0,
    p_false_neg: float = 0,
    initial_state: Any | None = None,
    given_fidelity_state: bool = True,
    interaction_cutoff: float = 0,
    eval_times: list[float] = [1.0],
    solver: Solver = Solver.TDVP,
    optimize_qubit_ordering: bool = False,
) -> Results:
    if given_fidelity_state:
        fidelity_state = create_antiferromagnetic_mps(len(seq.register.qubit_ids))
    else:
        fidelity_state = MPS.make(len(seq.register.qubit_ids), eigenstates=("r", "g"))

    if state_prep_error > 0.0 or p_false_pos > 0.0 or p_false_neg > 0.0:
        assert noise_model is None, "Provide either noise_model or SPAM values"

        runs_args = (
            {"runs": 1, "samples_per_run": 1} if state_prep_error > 0.0 else {}
        )  # Avoid Pulser warning

        noise_model = pulser.noise_model.NoiseModel(
            **runs_args,
            state_prep_error=state_prep_error,
            p_false_pos=p_false_pos,
            p_false_neg=p_false_neg,
        )
    else:
        if noise_model is None:
            noise_model = pulser.noise_model.NoiseModel()

    mps_config = MPSConfig(
        initial_state=initial_state,
        dt=dt,
        precision=1e-5,
        observables=[
            Occupation(evaluation_times=eval_times),
            BitStrings(evaluation_times=eval_times, num_shots=1000),
            Energy(evaluation_times=eval_times),
            EnergyVariance(evaluation_times=eval_times),
            EnergySecondMoment(evaluation_times=eval_times),
            CorrelationMatrix(evaluation_times=eval_times),
            StateResult(evaluation_times=eval_times),
            Fidelity(evaluation_times=eval_times, state=fidelity_state, tag_suffix="1"),
        ],
        noise_model=noise_model,
        interaction_cutoff=interaction_cutoff,
        optimize_qubit_ordering=optimize_qubit_ordering,
        solver=solver,
        gpu=False,
    )

    backend = MPSBackend(seq, config=mps_config)

    result = backend.run()

    return result


def simulate_line(n, **kwargs):
    seq = pulser_afm_sequence_grid(
        rows=1,
        columns=n,
        Omega_max=Omega_max,
        U=U,
        delta_0=delta_0,
        delta_f=delta_f,
        t_rise=t_rise,
        t_fall=t_fall,
    )
    return simulate(seq, **kwargs)


def get_proba(state: MPS, bitstring: str):
    # FIXME: use MPS factory method from bitstring
    one = torch.tensor([[[0], [1]]], dtype=dtype)
    zero = torch.tensor([[[1], [0]]], dtype=dtype)

    factors = [one if bitstring[i] == "1" else zero for i in range(state.num_sites)]

    return abs(state.inner(MPS(factors, eigenstates=("0", "1"))).item()) ** 2


Omega_max = 4 * 2 * torch.pi
U = Omega_max / 2
delta_0 = -6 * U
delta_f = 2 * U
t_rise = 500
t_fall = 1000


@pytest.mark.usefixtures("restore_rng_state")
def test_XY_3atoms() -> None:
    torch.manual_seed(seed)
    seq = pulser_XY_sequence_slm_mask(amplitude=25.0)

    result = simulate(seq, dt=10, given_fidelity_state=False)

    final_state: MPS = result.state[-1]
    final_vec = torch.einsum("abc,cde,efg->abdfg", *(final_state.factors)).reshape(8)

    expected_res = torch.tensor(
        [
            0.3799 + 0.7548j,
            -0.0378 - 0.2454j,
            -0.0615 - 0.3029j,
            0.0918 + 0.0803j,
            -0.0378 - 0.2454j,
            0.1272 + 0.1217j,
            0.0918 + 0.0803j,
            0.0592 + 0.0529j,
        ],
        device=final_state.factors[0].device,
        dtype=dtype,
    )

    # pulser magnetization: [0.11369719478579222, 0.13135032099209887, 0.11369719478579224]
    q_density = result.occupation[-1]

    max_bond_dim = final_state.get_max_bond_dim()
    assert max_bond_dim == 2
    assert approx(q_density.tolist(), abs=1e-3) == [0.114, 0.131, 0.114]
    assert torch.allclose(final_vec, expected_res, rtol=0, atol=1e-4)


@pytest.mark.usefixtures("restore_rng_state")
def test_XY_3atomswith_slm() -> None:
    torch.manual_seed(seed)
    seq = pulser_XY_sequence_slm_mask(amplitude=0.0, slm_masked_atoms=(1, 2))

    result = simulate(seq, dt=10, given_fidelity_state=False)

    final_state: MPS = result.state[-1]
    final_vec = torch.einsum("abc,cde,efg->abdfg", *(final_state.factors)).reshape(8)
    # pulser vector: 0.707,(−0.171+0.182j),(0.449−0.103j),0.0,(0.138−0.455j),1.761×10 −12,
    # −1.873×10−12j,0.0

    expected_res = torch.tensor(
        [
            -2.8668e-01 - 6.4639e-01j,
            -4.4031e-01 + 2.2194e-01j,
            -6.9743e-02 + 1.7001e-01j,
            -9.9920e-16 + 1.1553e-15j,
            -1.8146e-01 - 4.3607e-01j,
            9.9920e-16 + 6.5226e-16j,
            -1.0472e-16 - 2.1206e-15j,
            7.2999e-16 + 1.1104e-15j,
        ],
        device=final_state.factors[0].device,
        dtype=dtype,
    )
    # pulser magnetization: [0.229273341667555, 0.025689569652770146, 0.2450364924437465]
    q_density = result.occupation[-1]

    max_bond_dim = final_state.get_max_bond_dim()
    assert max_bond_dim == 2
    assert approx(q_density, abs=1e-3) == [0.223, 0.034, 0.243]
    assert torch.allclose(
        final_vec, expected_res, rtol=0, atol=1e-4
    )  # todo, compare against pulser results


@pytest.mark.usefixtures("restore_rng_state")
@pytest.mark.parametrize(
    "optimize_order",
    [
        False,
        True,
    ],
)
@pytest.mark.parametrize(
    "occupation",
    [
        False,
        True,
    ],
)
def test_end_to_end_domain_wall_ring(
    occupation: bool,
    optimize_order: bool,
) -> None:
    # This setup is sensitive to the permutation order in contrast to AFM state preparation
    torch.manual_seed(seed)

    num_qubits = 6
    seq = pulser_afm_sequence_ring(
        num_qubits=num_qubits,
        Omega_max=0,
        U=U,
        delta_0=delta_0,
        delta_f=delta_f,
        t_rise=1300,
        t_fall=1400,
    )

    initial_state = emu_mps.MPS.from_state_amplitudes(
        eigenstates=("r", "g"),
        amplitudes={(num_qubits // 2) * "r" + (num_qubits // 2) * "g": 1.0},
    )
    eval_times = [1 / 44, 1]  # 1/44 is 1 dt step
    observables = [
        BitStrings(evaluation_times=eval_times, num_shots=100),
        Energy(evaluation_times=eval_times),
        EnergyVariance(evaluation_times=eval_times),
        CorrelationMatrix(evaluation_times=eval_times),
    ]
    if occupation:
        observables.append(Occupation(evaluation_times=eval_times))
    # I want to test permutation results close to the initial state
    mps_config = MPSConfig(
        initial_state=initial_state,
        dt=100,
        precision=1e-5,
        observables=observables,
        optimize_qubit_ordering=optimize_order,
    )

    backend = MPSBackend(seq, config=mps_config)
    result = backend.run()

    ntime_step = 0
    bitstrings = result.bitstrings[ntime_step]
    energy = result.energy[ntime_step]
    energy_variance = result.energy_variance[ntime_step]
    expect_occup = torch.tensor([1, 1, 1, 0, 0, 0], dtype=torch.float64)
    correlation_matrix = result.correlation_matrix[ntime_step]
    expect_corr = torch.outer(expect_occup, expect_occup).to(dtype)

    assert result.atom_order == seq.register.qubit_ids
    assert bitstrings["111000"] == 100
    assert approx(energy, rel=1e-4) == 286.8718
    assert approx(energy_variance, abs=1e-5) == 0
    assert torch.allclose(expect_corr, correlation_matrix, atol=1e-3)
    if occupation:
        occupation = result.occupation[ntime_step]
        assert torch.allclose(expect_occup, occupation, atol=1e-3)


@pytest.mark.usefixtures("restore_rng_state")
def test_end_to_end_afm_ring() -> None:
    torch.manual_seed(seed)

    num_qubits = 10
    seq = pulser_afm_sequence_ring(
        num_qubits=num_qubits,
        Omega_max=Omega_max,
        U=U,
        delta_0=delta_0,
        delta_f=delta_f,
        t_rise=t_rise,
        t_fall=t_fall,
    )
    with patch("emu_mps.mps.torch.multinomial", side_effect=cpu_multinomial_wrapper):
        result = simulate(seq)

    final_time = -1
    bitstrings = result.bitstrings[final_time]
    occupation = result.occupation[final_time]
    energy = result.energy[final_time]
    energy_variance = result.energy_variance[final_time]
    second_moment_energy = result.energy_second_moment[final_time]
    state_fin = result.state[final_time]
    fidelity_fin = result.fidelity_1[final_time]
    max_bond_dim = state_fin.get_max_bond_dim()
    fidelity_st = create_antiferromagnetic_mps(num_qubits)
    assert max_bond_dim == 29
    assert fidelity_st.overlap(state_fin) == approx(fidelity_fin, abs=1e-10)

    assert bitstrings["1010101010"] == 138
    assert bitstrings["0101010101"] == 122

    # Comparing against EMU-SV -- state vector emulator
    assert approx(occupation, abs=1e-3) == [0.5782] * 10
    assert approx(occupation, rel=1e-3) == [0.5782] * 10

    assert approx(energy, abs=1e-2) == -115.3455
    assert approx(energy, rel=1e-4) == -115.3455

    assert approx(energy_variance, abs=1e-1) == 45.91
    assert approx(energy_variance, rel=1e-2) == 45.911

    assert approx(second_moment_energy, abs=0.45) == 13350.5
    assert approx(second_moment_energy, rel=1e-4) == 13350.5


@pytest.mark.usefixtures("restore_rng_state")
def test_dmrg_afm_ring() -> None:
    torch.manual_seed(seed)

    num_qubits = 10
    seq = pulser_afm_sequence_ring(
        num_qubits=num_qubits,
        Omega_max=Omega_max,
        U=U,
        delta_0=delta_0,
        delta_f=delta_f,
        t_rise=t_rise,
        t_fall=t_fall,
    )

    with patch("emu_mps.mps.torch.multinomial", side_effect=cpu_multinomial_wrapper):
        result = simulate(seq, solver=Solver.DMRG)

    final_time = -1
    bitstrings = result.bitstrings[final_time]
    occupation = result.occupation[final_time]
    energy = result.energy[final_time]
    energy_variance = result.energy_variance[final_time]
    second_moment_energy = result.energy_second_moment[final_time]
    state_fin = result.state[final_time]
    max_bond_dim = state_fin.get_max_bond_dim()
    fidelity_st = create_antiferromagnetic_mps(num_qubits, 1)
    occupation_even_sites = occupation[0::2]
    occupation_odd_sites = occupation[1::2]

    assert max_bond_dim == 4
    # check that the output state is the AFM state
    assert fidelity_st.overlap(state_fin) == approx(0.9735, abs=1e-3)
    assert bitstrings["0101010101"] == 972

    # check that the number operator should return 1 on even sites
    # and 0 elsewhere
    assert torch.allclose(
        occupation_even_sites, torch.tensor(0, dtype=torch.float64), atol=1e-2
    )
    assert torch.allclose(
        occupation_odd_sites, torch.tensor(1, dtype=torch.float64), atol=1e-3
    )

    assert torch.allclose(energy, torch.tensor(-124.0612, dtype=torch.float64), atol=1e-4)

    # check that energy variance should effectively be 0
    assert torch.allclose(
        energy_variance, torch.tensor(0, dtype=torch.float64), atol=1e-4
    )

    assert torch.allclose(
        second_moment_energy, torch.tensor(15391, dtype=torch.float64), atol=1e-1
    )


@pytest.mark.usefixtures("restore_rng_state")
def test_dmrg_afm_square_grid() -> None:
    torch.manual_seed(seed)

    seq = pulser_afm_sequence_grid(
        rows=3,
        columns=3,
        Omega_max=Omega_max,
        U=U,
        delta_0=delta_0,
        delta_f=delta_f,
        t_rise=t_rise,
        t_fall=t_fall,
    )

    result = simulate(seq, solver=Solver.DMRG)

    final_time = -1
    bitstrings = result.bitstrings[final_time]
    occupation = result.occupation[final_time]
    energy = result.energy[final_time]
    energy_variance = result.energy_variance[final_time]
    state_fin = result.state[final_time]
    fidelity_fin = result.fidelity_1[final_time]
    max_bond_dim = state_fin.get_max_bond_dim()
    fidelity_st = create_antiferromagnetic_mps(9)
    occupation_even_sites = occupation[0::2]
    occupation_odd_sites = occupation[1::2]

    assert max_bond_dim == 4
    # check that the output state is the AFM state
    assert fidelity_st.overlap(state_fin) == approx(fidelity_fin, abs=1e-10)
    assert bitstrings["101010101"] == 986
    assert torch.allclose(
        fidelity_fin, torch.tensor(0.9868, dtype=torch.float64), atol=1e-3
    )

    # check that the number operator should return 1 on even sites and 0 elsewhere
    assert torch.allclose(
        occupation_even_sites, torch.tensor(1, dtype=torch.float64), atol=1e-2
    )
    assert torch.allclose(
        occupation_odd_sites, torch.tensor(0, dtype=torch.float64), atol=1e-2
    )

    assert torch.allclose(energy, torch.tensor(-118.7510, dtype=torch.float64), atol=1e-4)

    # check that energy variance should effectively be 0
    assert torch.allclose(
        energy_variance, torch.tensor(0, dtype=torch.float64), atol=1e-5
    )


@pytest.mark.usefixtures("restore_rng_state")
def test_dmrg_large_detuning() -> None:
    # at very large detuning, the state should be stuck in the initial state
    # DMRG should exactly capture the product state of 9 qubits
    torch.manual_seed(seed)

    seq = pulser_afm_sequence_grid(
        rows=3,
        columns=3,
        Omega_max=0,
        U=U,
        delta_0=-50,
        delta_f=delta_f,
        t_rise=t_rise,
        t_fall=t_fall,
    )

    result = simulate(seq, solver=Solver.DMRG)

    final_time = -1
    bitstrings = result.bitstrings[final_time]
    occupation = result.occupation[final_time]
    energy_variance = result.energy_variance[final_time]
    state_fin = result.state[final_time]
    fidelity_fin = result.fidelity_1[final_time]
    max_bond_dim = state_fin.get_max_bond_dim()

    # check that the final state remains classical
    assert max_bond_dim == 1
    # check that it remains the initial state ["000000000"]
    assert bitstrings["000000000"] == 1000
    assert torch.allclose(fidelity_fin, torch.tensor(0, dtype=torch.float64), atol=1e-3)

    assert torch.allclose(occupation, torch.tensor(0, dtype=torch.float64), atol=1e-2)

    # check that energy variance should effectively be 0
    assert torch.allclose(
        energy_variance, torch.tensor(0, dtype=torch.float64), atol=1e-5
    )


@pytest.mark.usefixtures("restore_rng_state")
def test_end_to_end_afm_line_with_state_preparation_errors() -> None:
    torch.manual_seed(seed)
    with patch(
        "pulser._hamiltonian_data.hamiltonian_data.np.random.uniform"
    ) as bad_atoms_mock:
        bad_atoms_mock.return_value = np.array([0.2, 0.3, 0.4, 0.08])
        result = simulate_line(4, state_prep_error=0.1)
        final_state = result.state[-1]

    assert get_proba(final_state, "1110") == approx(0.56, abs=1e-2)
    assert get_proba(final_state, "1010") == approx(0.43, abs=1e-2)

    # A dark qubit at the end of the line gives the same result as a line with one less qubit.
    result = simulate_line(3)
    final_state = result.state[-1]

    assert get_proba(final_state, "111") == approx(0.56, abs=1e-2)
    assert get_proba(final_state, "101") == approx(0.43, abs=1e-2)

    with patch(
        "pulser._hamiltonian_data.hamiltonian_data.np.random.uniform"
    ) as bad_atoms_mock:
        bad_atoms_mock.return_value = np.array([0.2, 0.01, 0.3, 0.4])
        result = simulate_line(4, state_prep_error=0.1)
        final_state = result.state[-1]

    assert get_proba(final_state, "1011") == approx(0.95, abs=1e-2)

    # Results for a 2 qubit line.
    result = simulate_line(2)
    final_state = result.state[-1]
    assert get_proba(final_state, "11") == approx(0.95, abs=1e-2)

    with patch(
        "pulser._hamiltonian_data.hamiltonian_data.np.random.uniform"
    ) as bad_atoms_mock:
        bad_atoms_mock.return_value = np.array([0.05, 0.2, 0.3, 0.06])
        result = simulate_line(4, state_prep_error=0.1)
        final_state = result.state[-1]

    assert get_proba(final_state, "0110") == approx(0.95, abs=1e-2)

    # FIXME: When n-1 qubits are dark, the simulation fails!
    with patch(
        "pulser._hamiltonian_data.hamiltonian_data.np.random.uniform",
        new_callable=PropertyMock,
    ) as bad_atoms_mock:
        with pytest.raises(ValueError) as exception_info:
            bad_atoms_mock.return_value = np.array([0.01, 0.02, 0.11, 0.03])
            result = simulate_line(4, state_prep_error=0.1)
            final_state = result.state[-1]

    assert "For 1 qubit states, do state vector" in str(exception_info.value)


def test_end_to_end_afm_line_with_measurement_errors() -> None:
    with patch("emu_mps.mps.apply_measurement_errors") as apply_measurement_errors_mock:
        bitstrings = MagicMock()
        apply_measurement_errors_mock.return_value = bitstrings
        results = simulate_line(4, p_false_pos=0.0, p_false_neg=0.5)
        apply_measurement_errors_mock.assert_called_with(
            ANY, p_false_pos=0.0, p_false_neg=0.5
        )
        assert results.bitstrings[-1] is bitstrings


def test_initial_state() -> None:
    pulse = pulser.Pulse.ConstantAmplitude(
        0.0, pulser.waveforms.ConstantWaveform(10.0, 0.0), 0.0
    )
    reg = pulser.Register.rectangle(5, 1, spacing=1e10, prefix="q")
    seq = pulser.Sequence(reg, pulser.MockDevice)
    seq.declare_channel("ising_global", "rydberg_global")
    seq.add(pulse, "ising_global")  # do nothing in the pulse

    state = emu_mps.MPS.from_state_amplitudes(
        eigenstates=("r", "g"), amplitudes={"rrrrr": 1.0}
    )
    assert state.norm() == approx(1.0)  # assert unit norm

    state_result = emu_mps.StateResult(evaluation_times=[1.0])
    config = emu_mps.MPSConfig(observables=[state_result], initial_state=state)
    backend = emu_mps.MPSBackend(seq, config=config)
    results = backend.run()
    # assert that the initial state was used by the emulator
    assert results.get_result(state_result, 1.0).inner(state).real == approx(1.0)
    # but that it's a copy
    assert results.get_result(state_result, 1.0) is not state


def test_initial_state_copy() -> None:
    duration = 10.0
    pulse = pulser.Pulse.ConstantAmplitude(
        Omega_max, pulser.waveforms.RampWaveform(duration, delta_0, delta_f), 0.0
    )
    reg = pulser.Register.rectangle(5, 1, spacing=1e10, prefix="q")
    seq = pulser.Sequence(reg, pulser.MockDevice)
    seq.declare_channel("ising_global", "rydberg_global")
    seq.add(pulse, "ising_global")

    initial_state = emu_mps.MPS.from_state_amplitudes(
        eigenstates=("r", "g"), amplitudes={"rrrrr": 1.0}
    )

    config = emu_mps.MPSConfig(initial_state=initial_state)

    emu_mps.MPSBackend(seq, config=config).run()

    # Check the initial state's factors were not modified.
    assert all(
        torch.allclose(initial_state_factor, expected_initial_state_factor)
        for initial_state_factor, expected_initial_state_factor in zip(
            initial_state.factors,
            emu_mps.MPS.from_state_amplitudes(
                eigenstates=("r", "g"), amplitudes={"rrrrr": 1.0}
            ).factors,
        )
    )


@pytest.mark.parametrize("from_amplitudes", [False, True])
def test_initial_state_that_cannot_be_reordered(from_amplitudes: bool, capsys) -> None:
    # "b" sits between "a" and "c", so the optimal qubit ordering is not trivial
    reg = pulser.Register({"a": (0, 0), "c": (14, 0), "b": (7, 0)})
    seq = pulser.Sequence(reg, pulser.MockDevice)
    seq.declare_channel("ising_global", "rydberg_global")
    seq.add(pulser.Pulse.ConstantPulse(100, 0.0, 0.0, 0.0), "ising_global")

    # |rgg> (g at index 0, r at index 1) cannot be turned back into amplitudes
    r = torch.tensor([0.0, 1.0], dtype=dtype).reshape(1, 2, 1)
    g = torch.tensor([1.0, 0.0], dtype=dtype).reshape(1, 2, 1)
    if from_amplitudes:
        # created from amplitudes, then modified in place
        state = MPS.from_state_amplitudes(eigenstates=("r", "g"), amplitudes={"ggg": 1.0})
        state.factors[0] = r
    else:
        state = MPS([r, g, g], eigenstates=("r", "g"))

    config = MPSConfig(
        observables=[Occupation(evaluation_times=[1.0])], initial_state=state
    )
    results = MPSBackend(seq, config=config).run()
    out, _ = capsys.readouterr()
    assert "using `optimize_qubit_ordering = False` instead." in out
    assert torch.allclose(
        results.occupation[-1], torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
    )


@pytest.mark.usefixtures("restore_rng_state")
def test_end_to_end_afm_ring_with_noise() -> None:
    torch.manual_seed(seed)
    random.seed(0xDEADBEEF)

    num_qubits = 6
    seq = pulser_afm_sequence_ring(
        num_qubits=num_qubits,
        Omega_max=Omega_max,
        U=U,
        delta_0=delta_0,
        delta_f=delta_f,
        t_rise=t_rise,
        t_fall=t_fall,
    )

    noise_model = pulser.noise_model.NoiseModel(
        depolarizing_rate=0.3,  # High enough to trigger a jump.
    )
    with patch("emu_mps.mps.torch.multinomial", side_effect=cpu_multinomial_wrapper):
        result = simulate(seq, noise_model=noise_model)

    bitstrings = result.bitstrings[-1]
    final_state = result.state[-1]
    max_bond_dim = final_state.get_max_bond_dim()

    assert bitstrings["101010"] == 480
    assert bitstrings["010101"] == 478
    assert max_bond_dim == 8


@pytest.mark.usefixtures("restore_rng_state")
def test_end_to_end_spontaneous_emission() -> None:
    torch.manual_seed(seed)
    random.seed(0xDEADBEEF)

    # Sequence with no driving.
    duration = 10000
    rows, cols = 3, 4
    reg = pulser.Register.rectangle(
        rows, cols, pulser.devices.MockDevice.rydberg_blockade_radius(U), prefix="q"
    )
    seq = pulser.Sequence(reg, pulser.devices.MockDevice)
    seq.declare_channel("ising_global", "rydberg_global")
    seq.add(
        pulser.Pulse.ConstantAmplitude(
            amplitude=0.0,
            detuning=pulser.waveforms.ConstantWaveform(duration=duration, value=0.0),
            phase=0.0,
        ),
        "ising_global",
    )

    noise_model = pulser.noise_model.NoiseModel(
        relaxation_rate=0.1,
    )

    initial_state = emu_mps.MPS.from_state_amplitudes(
        eigenstates=("r", "g"), amplitudes={"rrrrrrrrrrrr": 1.0}
    )

    def check_baths(impl: MPSBackendImpl):
        # Mocking MPSBackendImpl.get_current_right_bath() to check that
        # the right baths administration happens properly when a quantum jump occurs.

        assert len(impl.right_baths) in [
            impl.state.num_sites - impl._sweep_index,
            impl.state.num_sites - impl._sweep_index - 1,
        ]

        expected_right_baths = right_baths(
            impl.state,
            impl.hamiltonian,
            final_qubit=impl.state.num_sites - len(impl.right_baths) + 1,
        )
        assert all(
            torch.allclose(actual, expected)
            for actual, expected in zip(impl.right_baths, expected_right_baths)
        )

        return impl.right_baths[-1]

    with patch(
        "emu_mps.mps_backend_impl.MPSBackendImpl.get_current_right_bath", autospec=True
    ) as get_current_right_bath_mock:
        get_current_right_bath_mock.side_effect = check_baths

        result = simulate(seq, noise_model=noise_model, initial_state=initial_state)

    final_state = result.state[-1]

    assert get_proba(final_state, "100000110000") == approx(1, abs=1e-2)

    # Aggregating results of many runs to check the exponential decrease of qubit density
    # would be too much for this unit test.


@pytest.mark.usefixtures("restore_rng_state")
def test_end_to_end_spontaneous_emission_rate() -> None:
    torch.manual_seed(seed)
    random.seed(0xDEADBEEF)

    # Sequence with no driving.
    duration = 10000
    rows, cols = 1, 2
    reg = pulser.Register.rectangle(rows, cols, 1e10, prefix="q")
    seq = pulser.Sequence(reg, pulser.devices.MockDevice)
    seq.declare_channel("ising_global", "rydberg_global")
    seq.add(
        pulser.Pulse.ConstantAmplitude(
            amplitude=0.0,
            detuning=pulser.waveforms.ConstantWaveform(duration=duration, value=0.0),
            phase=0.0,
        ),
        "ising_global",
    )

    noise_model = pulser.noise_model.NoiseModel(relaxation_rate=0.1)

    initial_state = emu_mps.MPS.from_state_amplitudes(
        eigenstates=["g", "r"], amplitudes={"rr": 1.0}
    )
    results = []
    for _ in range(100):
        results.append(
            simulate(
                seq,
                noise_model=noise_model,
                initial_state=initial_state,
                dt=duration,  # dt = 10_000.0
                optimize_qubit_ordering=False,
            )
        )

    counts = {}
    # round probabilities to merge 1.0 and 0.9999999999999998 etc.
    for string in ["00", "01", "10", "11"]:
        counts[string] = Counter(
            [round(get_proba(result.state[-1], string)) for result in results]
        )[1]

    # the exact rates are {"11":0.135, "01":0.233, "10":0.233, "00":0.400}
    expected_counts = {"11": 16, "01": 17, "10": 23, "00": 44}

    assert counts == expected_counts

    occu_list = [
        result.occupation[-1] for result in results
    ]  # to trigger the occupation observable

    avg_occ = sum(occu_list) / len(occu_list)
    assert torch.allclose(
        avg_occ, torch.tensor([0.3900, 0.3300], dtype=torch.float64), atol=1e-3
    )


def test_laser_waist() -> None:
    duration = 1000
    reg = pulser.Register.from_coordinates(
        [(0.0, 0.0), (10.0, 0.0)], center=False, prefix="q"
    )
    seq = pulser.Sequence(reg, pulser.devices.MockDevice)
    seq.declare_channel("ising_global", "rydberg_global")
    seq.declare_channel("ising_local", "rydberg_local")
    seq.add(
        pulser.Pulse.ConstantAmplitude(
            amplitude=torch.pi,
            detuning=pulser.waveforms.ConstantWaveform(duration=duration, value=0.0),
            phase=0.0,
        ),
        "ising_global",
    )
    e_inv = 0.36787944117144233
    seq.target(seq.register.qubit_ids[1], "ising_local")
    seq.add(
        pulser.Pulse.ConstantAmplitude(
            amplitude=torch.pi * (1 - e_inv),
            detuning=pulser.waveforms.ConstantWaveform(duration=duration, value=0.0),
            phase=0.0,
        ),
        "ising_local",
    )

    noise_model = pulser.noise_model.NoiseModel(
        laser_waist=10.0,
    )

    result = simulate(seq, noise_model=noise_model, dt=10, interaction_cutoff=100)

    final_state = result.state[-1]

    assert pytest.approx(final_state.norm()) == 1.0

    expected_state = emu_mps.MPS.from_state_amplitudes(
        eigenstates=("r", "g"), amplitudes={"rr": 1.0}
    )

    assert pytest.approx(final_state.inner(expected_state)) == -1.0


def test_autosave(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    duration = 300
    rows, cols = 2, 3
    reg = pulser.Register.rectangle(
        rows, cols, pulser.devices.MockDevice.rydberg_blockade_radius(U), prefix="q"
    )
    seq = pulser.Sequence(reg, pulser.devices.MockDevice)
    seq.declare_channel("ising_global", "rydberg_global")
    seq.add(
        pulser.Pulse.ConstantAmplitude(
            amplitude=torch.pi,
            detuning=pulser.waveforms.ConstantWaveform(duration=duration, value=0.0),
            phase=0.0,
        ),
        "ising_global",
    )

    evaluation_times = [1.0 / 30.0, 1.0 / 3.0, 0.5]
    energy = Energy(evaluation_times=evaluation_times)
    occupation = Occupation(evaluation_times=evaluation_times)

    save_simulation_original = MPSBackendImpl.save_simulation
    save_file = None

    counter = 100  # Number of simulation steps before crashing

    def save_simulation_mock_side_effect(self):
        nonlocal counter
        counter -= 1
        if counter > 0:
            self.last_save_time = time.time() + 999
            return save_simulation_original(self)

        assert self._timestep_index == 11

        self.last_save_time = 0  # Trigger saving regardless of time
        save_simulation_original(self)
        nonlocal save_file
        save_file = self.autosave_file
        raise Exception("Process killed!")

    with patch.object(
        MPSBackendImpl, "save_simulation", autospec=True
    ) as save_simulation_mock:
        save_simulation_mock.side_effect = save_simulation_mock_side_effect

        with pytest.raises(Exception) as e:
            MPSBackend(
                seq, config=MPSConfig(observables=[energy, occupation], autosave_dt=600)
            ).run()

        assert str(e.value) == "Process killed!"

    assert save_file is not None and save_file.is_file()
    results_after_resume = MPSBackend.resume(save_file)

    assert not save_file.is_file()

    results_expected = MPSBackend(
        seq, config=MPSConfig(observables=[energy, occupation], autosave_dt=600)
    ).run()

    # the register is reordered internally, so this checks resume() undoes it
    assert results_after_resume.atom_order == results_expected.atom_order
    for t in evaluation_times:
        assert torch.allclose(
            results_after_resume.get_result("energy", t),
            results_expected.get_result("energy", t),
        )
        assert torch.allclose(
            results_after_resume.get_result("occupation", t),
            results_expected.get_result("occupation", t),
        )


def test_obs_after_autosave() -> None:
    duration = 300
    rows, cols = 2, 3
    reg = pulser.Register.rectangle(
        rows, cols, pulser.devices.MockDevice.rydberg_blockade_radius(U), prefix="q"
    )
    seq = pulser.Sequence(reg, pulser.devices.MockDevice)
    seq.declare_channel("ising_global", "rydberg_global")
    seq.add(
        pulser.Pulse.ConstantAmplitude(
            amplitude=torch.pi,
            detuning=pulser.waveforms.ConstantWaveform(duration=duration, value=0.0),
            phase=0.0,
        ),
        "ising_global",
    )

    evaluation_times = [1.0 / 30.0, 1.0 / 3.0, 0.5]
    energy = Energy(evaluation_times=evaluation_times)
    correlation = CorrelationMatrix(evaluation_times=evaluation_times)
    occupation = Occupation(evaluation_times=evaluation_times)

    save_simulation_original = MPSBackendImpl.save_simulation

    def save_simulation_mock_side_effect(self):
        self.last_save_time = 0  # save at each timestep
        return save_simulation_original(self)

    with patch.object(
        MPSBackendImpl, "save_simulation", autospec=True
    ) as save_simulation_mock:
        save_simulation_mock.side_effect = save_simulation_mock_side_effect

        results = MPSBackend(
            seq, config=MPSConfig(observables=[energy, correlation, occupation])
        ).run()
    assert all([isinstance(x, torch.Tensor) for x in results.energy])
    assert all([isinstance(x, torch.Tensor) for x in results.occupation])
    assert all([isinstance(x, torch.Tensor) for x in results.correlation_matrix])


def test_run_after_deserialize():
    reg = pulser.Register({"q0": (-5, 0), "q1": (5, 0)})

    seq = pulser.Sequence(reg, pulser.MockDevice)
    seq.declare_channel("rydberg_global", "rydberg_global")
    t = seq.declare_variable("t", dtype=int)

    amp_wf = pulser.BlackmanWaveform(t, np.pi)
    det_wf = pulser.RampWaveform(t, -5, 5)
    seq.add(pulser.Pulse(amp_wf, det_wf, 0), "rydberg_global")
    seq = seq.build(t=2000)

    fidelity_state = MPS.from_state_amplitudes(
        eigenstates=("r", "g"), amplitudes={"rr": 1.0}
    )
    operations = [(1.0, [({"rg": 1.0, "gr": 1.0}, [0, 1])])]
    op_to_measure = MPO.from_operator_repr(
        eigenstates=("r", "g"), n_qudits=2, operations=operations
    )
    fidelity = pulser.backend.Fidelity(state=fidelity_state, evaluation_times=[1.0])
    expectation = pulser.backend.Expectation(op_to_measure, evaluation_times=[1.0])
    mps_config = MPSConfig(observables=[fidelity, expectation])
    config_string = mps_config.to_abstract_repr()
    config = MPSConfig.from_abstract_repr(config_string)
    mps_bknd = MPSBackend(seq, config=config)
    mps_results = mps_bknd.run()
    assert torch.allclose(
        mps_results.fidelity[-1], torch.tensor(0.1691, dtype=torch.float64), atol=1e-4
    )
    assert torch.allclose(
        mps_results.expectation[-1],
        torch.tensor(0.9728 + 0.0j, dtype=dtype),
        atol=1e-4,
    )


@pytest.mark.usefixtures("restore_rng_state")
def test_leakage_rates():
    """Verigy the leakage rates"""
    torch.manual_seed(seed)
    random.seed(0xDEADBEEF)

    duration = 500
    natoms = 2
    spacing = 10000  # avoid interactions
    seq = pulser_constant_2pi_pulse_sequence(
        natoms,
        duration=duration,
        spacing=spacing,
    )

    # pulser convention of rydberg basis
    basisx = torch.tensor([0.0, 0.0, 1.0], dtype=dtype).reshape(3, 1)
    basisg = torch.tensor([0.0, 1.0, 0.0], dtype=dtype).reshape(3, 1)
    basisr = torch.tensor([1.0, 0.0, 0.0], dtype=dtype).reshape(3, 1)

    eff_rate = [2.0] * natoms
    eff_ops1 = basisx @ basisg.T  # |x><g| operator
    eff_ops2 = basisx @ basisr.T  # |x><r| operator
    eff_ops = [eff_ops1, eff_ops2]

    noise_model = pulser.NoiseModel(
        eff_noise_rates=eff_rate,
        eff_noise_opers=eff_ops,
        with_leakage=True,
    )
    dt = 10.0
    eval_times = [1.0]

    xx = basisx @ basisx.T
    mpo1 = xx.reshape(1, 3, 3, 1)
    mpo2 = xx.reshape(1, 3, 3, 1)

    # almost the identity
    iden20 = torch.zeros(3, 3, dtype=dtype)
    iden20[0, 0] = 1.0
    iden20[1, 1] = 1.0

    mpo_iden20 = iden20.reshape(1, 3, 3, 1)

    # crete the MPOs
    both_leakage = MPO([mpo1, mpo2])
    one_leaked = MPO([mpo1, mpo_iden20]) + MPO([mpo_iden20, mpo1])
    no_leaked = MPO([mpo_iden20, mpo_iden20])

    config = MPSConfig(
        gpu=False,
        dt=dt,
        observables=[
            Expectation(
                operator=both_leakage, evaluation_times=eval_times, tag_suffix="xx"
            ),
            Expectation(
                operator=one_leaked, evaluation_times=eval_times, tag_suffix="ox"
            ),
            Expectation(operator=no_leaked, evaluation_times=eval_times, tag_suffix="nn"),
        ],
        noise_model=noise_model,
        optimize_qubit_ordering=False,
    )
    simul = MPSBackend(seq, config=config)

    results = []
    nruns = 20  # short executation time
    for _ in range(nruns):
        results.append(simul.run())

    aggregated_results = pulser.backend.Results.aggregate(results)

    rate = eff_rate[0]
    t = duration
    rate_base = math.exp(-rate * t / 1000)

    # both leaked probability
    both_leaked = (1 - rate_base) ** 2

    # one leaked probability
    one_leaked = 2 * rate_base * (1 - rate_base)

    # none leaked probability
    none_leaked = math.exp(-2 * rate * duration / 1000)

    assert aggregated_results.expectation_ox[0] == approx(one_leaked, abs=1e-1)
    assert aggregated_results.expectation_xx[0] == approx(both_leaked, abs=1e-1)
    assert aggregated_results.expectation_nn[0] == approx(none_leaked, abs=1e-1)


@pytest.mark.usefixtures("restore_rng_state")
def test_leakage_3x3_matrices():
    """Verifying that 3x3 operators work as intended when leakage is 0.0."""
    torch.manual_seed(seed)
    random.seed(0xDEADBEEF)

    duration = 500
    natoms = 2
    spacing = 10000
    seq = pulser_constant_2pi_pulse_sequence(natoms, duration=duration, spacing=spacing)

    # pulser convention of rydberg basis
    basisx = torch.tensor([0.0, 0.0, 1.0], dtype=dtype).reshape(3, 1)
    basisg = torch.tensor([0.0, 1.0, 0.0], dtype=dtype).reshape(3, 1)
    basisr = torch.tensor([1.0, 0.0, 0.0], dtype=dtype).reshape(3, 1)

    eff_rate = [0.0] * natoms  # 0.0 for testing only operators
    eff_ops1 = basisx @ basisg.T  # |x><g| operator
    eff_ops2 = basisx @ basisr.T  # |x><r| operator
    eff_ops = [eff_ops1, eff_ops2]

    noise_model = pulser.NoiseModel(
        eff_noise_rates=eff_rate,
        eff_noise_opers=eff_ops,
        with_leakage=True,
    )
    dt = 10.0
    eval_times = [1.0]

    fidelity_state = MPS.from_state_amplitudes(
        eigenstates=("r", "g", "x"), amplitudes={"rr": 1.0}
    )

    config = MPSConfig(
        gpu=False,
        dt=dt,
        observables=[
            BitStrings(evaluation_times=eval_times, num_shots=1000),
            Occupation(evaluation_times=eval_times),
            Energy(evaluation_times=eval_times),
            StateResult(evaluation_times=eval_times),
            Fidelity(evaluation_times=eval_times, state=fidelity_state, tag_suffix="1"),
        ],
        noise_model=noise_model,
        optimize_qubit_ordering=False,
    )
    simul = MPSBackend(seq, config=config)

    results = []
    nruns = 20  # *000 total shots
    for _ in range(nruns):
        with patch("emu_mps.mps.torch.multinomial", side_effect=cpu_multinomial_wrapper):
            results.append(simul.run())

    aggregated_results = pulser.backend.Results.aggregate(results)

    bitstrings = aggregated_results.bitstrings[-1]

    occupation_value = aggregated_results.occupation[-1]

    energy = aggregated_results.energy

    fidelity_state_result = aggregated_results.fidelity_1[-1]

    assert bitstrings["11"] == 20000  # result without leakage
    assert torch.allclose(
        occupation_value,
        torch.tensor([1.0] * natoms, dtype=torch.float64),
    )  # all in Rydberg state

    assert torch.allclose(energy[0], torch.tensor(0.0, dtype=torch.float64))

    assert fidelity_state_result == approx(1.0, abs=1e-2)

    final_mps_1 = torch.tensor([0.0, 1.0, 0.0], dtype=dtype).reshape(1, 3, 1)
    final_state = MPS([final_mps_1, final_mps_1], eigenstates=("r", "g", "x"), gpu=False)
    for result in results:
        assert result.state[-1].overlap(final_state) == approx(1.0, abs=1e-2)


def test_end_to_end_observable_time_as_in_pulser():
    T = 20  # 16 is min
    dt = 2.5

    reg = pulser.Register({"q0": [-3, 0], "q1": [3, 0]})
    seq = pulser.Sequence(reg, pulser.AnalogDevice)
    seq.declare_channel("ryd", "rydberg_global")
    pulse = pulser.Pulse.ConstantPulse(T, 5, 0, 0)
    seq.add(pulse, channel="ryd")

    eval_times = [0.0, 1 / 3, 1.0]  # emulators ignored initial time 0
    occ = Occupation(evaluation_times=eval_times)
    obs = (occ,)

    mps_config = MPSConfig(dt=dt, observables=obs, log_level=logging.WARN)
    mps_backend = MPSBackend(seq, config=mps_config)
    mps_results = mps_backend.run()

    mps_occ_t = mps_results.get_result_times(occ)
    expected = [0.0, 0.3333333333333333, 1.0]

    assert np.allclose(mps_occ_t, expected), f"\nmps = {mps_occ_t}, \nq = {expected}"


def test_trajectories():
    reg = pulser.Register({"q0": [-1e5, 0], "q1": [1e5, 0], "q2": [0, 1e5]})
    seq = pulser.Sequence(reg, pulser.MockDevice)
    seq.declare_channel("ryd", "rydberg_global")
    seq.add(
        pulser.Pulse.ConstantDetuning(pulser.BlackmanWaveform(100, torch.pi), 0.0, 0.0),
        "ryd",
    )

    occup = Occupation(evaluation_times=[1.0])

    mps_config = MPSConfig(
        observables=(occup,),
        log_level=logging.WARN,
        n_trajectories=3,
        noise_model=pulser.NoiseModel(state_prep_error=1 / 3),
        interaction_cutoff=1e-10,
        optimize_qubit_ordering=False,  # bad atoms are not reordered
    )
    with patch(
        "pulser._hamiltonian_data.hamiltonian_data.np.random.uniform"
    ) as bad_atoms_mock:
        bad_atoms_mock.side_effect = [
            np.array([0.1, 0.5, 0.6]),
            np.array([0.5, 0.1, 0.6]),
            np.array([0.5, 0.6, 0.1]),
        ]
        mps_backend = MPSBackend(seq, config=mps_config)
        mps_results = mps_backend.run()

    assert torch.allclose(
        mps_results.occupation[-1], torch.ones(3, dtype=torch.float64) * 0.6667, atol=1e-4
    )


def test_observables_time_0():
    seq = pulser_afm_sequence_grid(
        rows=2,
        columns=1,
        Omega_max=Omega_max,
        U=U,
        delta_0=delta_0,
        delta_f=delta_f,
        t_rise=10,
        t_fall=10,
    )

    observables = [
        Energy(evaluation_times=[0]),
    ]
    noise_model = pulser.noise_model.NoiseModel(depolarizing_rate=0.2)

    config = emu_mps.MPSConfig(
        observables=observables,
        noise_model=noise_model,
    )
    backend = emu_mps.MPSBackend(seq, config=config)
    result = backend.run()

    assert torch.isreal(result.energy[0])


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_run_from_sequence_data(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("This test needs a GPU with CUDA installed")
    duration = 100
    dt = 10

    occup = Occupation(
        evaluation_times=[dt * x / duration for x in range(duration // dt + 1)]
    )

    config = MPSConfig(
        observables=[occup],
        log_level=logging.WARN,
        interaction_cutoff=1e-10,
        optimize_qubit_ordering=False,  # bad atoms are not reordered
    )

    omega = torch.tensor(
        [
            [0.7092 + 0.0j, 0.7092 + 0.0j, 0.7092 + 0.0j],
            [7.8431 + 0.0j, 7.8431 + 0.0j, 7.8431 + 0.0j],
            [26.2913 + 0.0j, 26.2913 + 0.0j, 26.2913 + 0.0j],
            [53.0011 + 0.0j, 53.0011 + 0.0j, 53.0011 + 0.0j],
            [73.0656 + 0.0j, 73.0656 + 0.0j, 73.0656 + 0.0j],
            [71.8630 + 0.0j, 71.8630 + 0.0j, 71.8630 + 0.0j],
            [50.3238 + 0.0j, 50.3238 + 0.0j, 50.3238 + 0.0j],
            [23.9187 + 0.0j, 23.9187 + 0.0j, 23.9187 + 0.0j],
            [6.6745 + 0.0j, 6.6745 + 0.0j, 6.6745 + 0.0j],
            [0.4483 + 0.0j, 0.4483 + 0.0j, 0.4483 + 0.0j],
        ],
        dtype=torch.complex128,
    )

    seq_data = SequenceData(
        omega=omega,
        delta=torch.zeros_like(omega),
        phi=torch.zeros_like(omega),
        interaction_matrix=lambda x: torch.zeros(
            (1, 3, 3), device=device, dtype=torch.float64
        ),
        qubit_ids=("q0", "q1", "q2"),
        bad_atoms=(False, False, False),
        lindblad_ops=[],
        state_prep_error=0.0,
        target_times=[dt * x for x in range(duration // dt + 1)],
        eigenstates=["r", "g"],
        hamiltonian_type=HamiltonianType.Rydberg,
        has_stochastic_noise=False,
    )

    results = MPSBackend._run_from_sequence_data(seq_data, config)

    assert set(results._tagmap.keys()) == {"occupation", "statistics"}
    assert results.get_result_times("occupation") == occup.evaluation_times.tolist()
    assert results.occupation[0] == pytest.approx(0.0)
    assert results.occupation[-1] == pytest.approx(1.0)


def test_qubit_reordering_no_interaction():
    reg = pulser.Register.rectangle(4, 4, spacing=1e10, prefix="q")
    seq = pulser.Sequence(reg, pulser.MockDevice)
    seq.declare_channel("ising", "rydberg_local")
    seq.target(["q4", "q5"], "ising")
    duration = 1000
    seq.add(
        pulser.Pulse.ConstantAmplitude(
            amplitude=torch.pi,
            detuning=pulser.waveforms.ConstantWaveform(duration=duration, value=0.0),
            phase=0.0,
        ),
        "ising",
    )

    config = MPSConfig(observables=[Occupation()], dt=100)
    backend = MPSBackend(seq, config=config)
    with patch("emu_mps.mps_backend_impl.optimat.minimize_bandwidth") as reordering_mock:
        reordering_mock.return_value = torch.tensor(
            [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
        )
        results = backend.run()
    occ = np.array(results.occupation[-1])
    expected_occ = np.zeros_like(occ)
    expected_occ[4] = 1
    expected_occ[5] = 1
    np.testing.assert_allclose(occ, expected_occ)


@pytest.mark.usefixtures("restore_rng_state")
@pytest.mark.skipif(DEVICE_COUNT == 0, reason="Requires a GPU")
@pytest.mark.parametrize("relaxation_rate", (0.0, 0.05))
def test_inactive_baths_are_kept_on_cpu(relaxation_rate):
    # Check that during time evolution on GPU, only the baths in use
    # (including at most one prefetched bath per stack) reside on the GPU.
    torch.manual_seed(seed)
    random.seed(seed)

    seq = pulser_afm_sequence_ring(
        num_qubits=6,
        Omega_max=Omega_max,
        U=U,
        delta_0=delta_0,
        delta_f=delta_f,
        t_rise=t_rise,
        t_fall=t_fall,
    )

    original_evolve = MPSBackendImpl._evolve
    saw_offloaded_bath = False

    def checked_evolve(self, *indices, **kwargs):
        nonlocal saw_offloaded_bath
        assert self.left_baths[-1].is_cuda
        assert self.right_baths[-1].is_cuda
        for bath in self.left_baths[:-2] + self.right_baths[:-2]:
            # deallocated baths (numel == 0) still record their original device
            assert not bath.is_cuda or bath.numel() == 0
            saw_offloaded_bath |= not bath.is_cuda
        return original_evolve(self, *indices, **kwargs)

    noise_model = (
        pulser.noise_model.NoiseModel(relaxation_rate=relaxation_rate)
        if relaxation_rate > 0
        else pulser.noise_model.NoiseModel()
    )
    config = MPSConfig(
        dt=10,
        gpu=True,
        observables=[Occupation(evaluation_times=[1.0])],
        noise_model=noise_model,
        log_level=logging.WARN,
        optimize_qubit_ordering=False,
    )

    with patch.object(MPSBackendImpl, "_evolve", checked_evolve):
        MPSBackend(seq, config=config).run()

    assert saw_offloaded_bath


def test_bad_qubit_reordering():
    fl = torch.float64
    cp = torch.complex128
    seq = SequenceData(
        omega=torch.ones((100, 3), dtype=cp) * (torch.pi),
        delta=torch.zeros((100, 3), dtype=cp),
        phi=torch.zeros((100, 3), dtype=cp),
        interaction_matrix=lambda x: torch.tensor(
            [[[0.0, 0.0, 1e10], [0.0, 0.0, 0.0], [1e10, 0.0, 0.0]]], dtype=fl
        ),
        qubit_ids=("q0", "q1", "q2"),
        bad_atoms=(False, True, False),
        lindblad_ops=[],
        state_prep_error=0.3,
        target_times=[10 * n for n in range(101)],
        eigenstates=["r", "g"],
        hamiltonian_type=HamiltonianType.Rydberg,
        has_stochastic_noise=True,
    )
    config = MPSConfig(
        observables=[Occupation(evaluation_times=[1.0])], optimize_qubit_ordering=True
    )
    results = MPSBackend._run_from_sequence_data(seq, config)
    occupation = results.occupation
    # there was a bug where the dark qubit filter wasn't reordered.
    # one of the interacting qubits was put in the missing center
    # then it was masked and the occupation on the remaining qubits
    # would be 1 as a pi-pulse without blockade would do
    assert torch.allclose(
        occupation[0],
        torch.tensor([0.3166, 0.0000, 0.3166], dtype=torch.float64),
        atol=1e-4,
    )


@pytest.mark.usefixtures("restore_rng_state")
@pytest.mark.skipif(DEVICE_COUNT == 0, reason="Requires a GPU")
@pytest.mark.parametrize("noise_model", [None, pulser.NoiseModel(dephasing_rate=0.1)])
def test_observables_returned_on_cpu(
    noise_model: pulser.NoiseModel | None,
) -> None:
    register = pulser.Register.from_coordinates([(0, 0), (6, 0)], prefix="q")
    seq = pulser.Sequence(register, pulser.MockDevice)
    seq.declare_channel("ch", "rydberg_global")
    seq.add(pulser.Pulse.ConstantPulse(100, 1.0, 0.0, 0.0), "ch")
    state = MPS.from_state_amplitudes(eigenstates=("r", "g"), amplitudes={"gg": 1.0})
    observables = [
        Fidelity(state),
        Energy(),
        EnergyVariance(),
        EnergySecondMoment(),
        Occupation(),
        CorrelationMatrix(),
    ]
    config = MPSConfig(observables=observables, noise_model=noise_model, gpu=True)
    results = MPSBackend(seq, config=config).run()

    not_on_cpu = [
        obs.tag
        for obs in observables
        if results.get_result(obs, 1.0).device.type != "cpu"
    ]
    assert not_on_cpu == []
