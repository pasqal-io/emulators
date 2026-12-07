import logging
import math
import random
from typing import Any
from unittest.mock import ANY, MagicMock, patch

import numpy as np
import pulser
import pulser.noise_model
import pytest
import torch
from pytest import approx


from emu_sv import (
    SVBackend,
    SVConfig,
    BitStrings,
    CorrelationMatrix,
    DenseOperator,
    DensityMatrix,
    Energy,
    EnergySecondMoment,
    EnergyVariance,
    Expectation,
    Fidelity,
    Occupation,
    Results,
    SparseOperator,
    StateResult,
    StateVector,
    Solver,
)

from test.utils_testing import (
    pulser_afm_sequence_grid,
    pulser_afm_sequence_ring,
    pulser_blackman,
)

seed = 1337


Omega_max = 4 * 2 * torch.pi
U = Omega_max / 2
delta_0 = -6 * U
delta_f = 2 * U
t_rise = 500
t_fall = 1000

dtype = torch.complex128
dtype_f64 = torch.float64
gpu = False  # if True, bitstrigs and energy variance will fail

device = "cpu" if not gpu else "cuda"
krylov_tolerance = 1e-5


def create_antiferromagnetic_state_vector(
    num_qubits: int, gpu: bool = True
) -> StateVector:
    factors = [torch.zeros(2, dtype=dtype) for _ in range(num_qubits)]
    for i in range(num_qubits):
        if i % 2:
            factors[i][0] = 1.0
        else:
            factors[i][1] = 1.0

    afm_vec = factors[0]
    for i in factors[1:]:
        afm_vec = torch.kron(afm_vec, i)

    return StateVector(afm_vec, gpu=gpu)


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
    gpu: bool = True,
    num_shots: int = 1000,
) -> Results:
    n_qubits = len(seq.register.qubit_ids)
    if noise_model is None:
        noise_model = pulser.noise_model.NoiseModel()

    if given_fidelity_state:
        fidelity_state = create_antiferromagnetic_state_vector(n_qubits, gpu=gpu)
    else:
        fidelity_state = StateVector.make(n_qubits, gpu=gpu)  # make |00.0>

    if state_prep_error > 0.0 or p_false_pos > 0.0 or p_false_neg > 0.0:

        runs_args = (
            {"runs": 1, "samples_per_run": 1} if state_prep_error > 0.0 else {}
        )  # Avoid Pulser warning

        noise_model = pulser.noise_model.NoiseModel(
            **runs_args,
            state_prep_error=state_prep_error,
            p_false_pos=p_false_pos,
            p_false_neg=p_false_neg,
        )

    times = [1.0]
    sv_config = SVConfig(
        initial_state=initial_state,
        dt=dt,
        krylov_tolerance=krylov_tolerance,
        observables=[
            StateResult(evaluation_times=times),
            BitStrings(evaluation_times=times, num_shots=num_shots),
            Fidelity(evaluation_times=times, state=fidelity_state, tag_suffix="1"),
            Occupation(evaluation_times=times),
            Energy(evaluation_times=times),
            EnergyVariance(evaluation_times=times),
            EnergySecondMoment(evaluation_times=times),
            CorrelationMatrix(evaluation_times=times),  # TODO: add a test for this
        ],
        noise_model=noise_model,
        gpu=gpu,
        interaction_cutoff=interaction_cutoff,
    )

    backend = SVBackend(seq, config=sv_config)
    result = backend.run()
    return result


def simulate_with_den_matrix(
    seq: pulser.Sequence,
    *,
    dt: float = 100.0,
    noise_model: Any,
    state_prep_error: float = 0,
    p_false_pos: float = 0,
    p_false_neg: float = 0,
    initial_state: Any | None = None,
    given_fidelity_state: bool = True,
    interaction_cutoff: float = 0,
    gpu: bool = True,
    num_shots: int = 1000,
) -> Results:
    n_qubits = len(seq.register.qubit_ids)

    if given_fidelity_state:
        fidelity_state = DensityMatrix.from_state_vector(
            create_antiferromagnetic_state_vector(n_qubits, gpu=gpu)
        )
    else:
        fidelity_state = DensityMatrix.make(n_qubits, gpu=gpu)  # make |00.0>

    if state_prep_error > 0.0 or p_false_pos > 0.0 or p_false_neg > 0.0:
        assert noise_model is not None, "Provide either noise_model or SPAM values"

    times = [1.0]
    sv_config = SVConfig(
        initial_state=initial_state,
        dt=dt,
        krylov_tolerance=krylov_tolerance,
        observables=[
            StateResult(evaluation_times=times),
            BitStrings(evaluation_times=times, num_shots=num_shots),
            Fidelity(evaluation_times=times, state=fidelity_state, tag_suffix="1"),
            Occupation(evaluation_times=times),
            Energy(evaluation_times=times),
            CorrelationMatrix(evaluation_times=times),  # TODO: add a test for this
            EnergySecondMoment(evaluation_times=times),
            EnergyVariance(evaluation_times=times),
        ],
        noise_model=noise_model,
        gpu=gpu,
        interaction_cutoff=interaction_cutoff,
    )

    backend = SVBackend(seq, config=sv_config)
    result = backend.run()
    return result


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

    result = simulate(
        seq, gpu=gpu
    )  # only run on cpu, bitstring sampling is device dependent

    final_time = -1  # seq.get_duration()
    bitstrings = result.bitstrings[final_time]
    final_state = result.state[final_time]
    final_fidelity = result.fidelity_1[final_time]

    fidelity_state = create_antiferromagnetic_state_vector(num_qubits, gpu=gpu)

    assert bitstrings["10" * int(num_qubits / 2)] == 136
    assert bitstrings["01" * int(num_qubits / 2)] == 159
    assert torch.allclose(fidelity_state.overlap(final_state), final_fidelity, atol=1e-10)

    assert result.atom_order == tuple(f"q{i}" for i in range(num_qubits))

    occupation = result.occupation[final_time]

    assert torch.allclose(
        torch.tensor([0.578] * num_qubits, dtype=dtype_f64), occupation, atol=1e-3
    )

    energy = result.energy[final_time]  # (-115.34554274708604-2.1316282072803006e-14j)
    assert torch.allclose(
        energy, torch.tensor(-115.34558020797967, device=device, dtype=dtype_f64)
    )

    energy_variance = result.energy_variance[final_time]  # 45.911110563993134
    assert torch.allclose(
        energy_variance,
        torch.tensor(45.91111056399, dtype=dtype_f64, device=device),
        rtol=3e-3,
    )

    energy_second_moment = result.energy_second_moment[final_time]  # 13350.505342183847
    assert torch.allclose(
        energy_second_moment,
        torch.tensor(13350.5053421, dtype=dtype_f64, device=device),
    )


@pytest.mark.usefixtures("restore_rng_state")
def test_end_to_end_afm_ring_with_effective_noise() -> None:
    torch.manual_seed(seed)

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
        depolarizing_rate=0.1,
        dephasing_rate=0.1,
    )

    result = simulate_with_den_matrix(
        seq, noise_model=noise_model, gpu=gpu
    )  # only run on cpu, bitstring sampling is device dependent

    final_time = -1  # seq.get_duration()
    bitstrings = result.bitstrings[final_time]
    final_state = result.state[final_time]
    final_fidelity = result.fidelity_1[final_time]

    fidelity_state = DensityMatrix.from_state_vector(
        create_antiferromagnetic_state_vector(num_qubits, gpu=gpu)
    )
    assert bitstrings["10" * int(num_qubits / 2)] == 173
    assert bitstrings["01" * int(num_qubits / 2)] == 168

    assert torch.allclose(fidelity_state.overlap(final_state), final_fidelity, atol=1e-10)

    occupation = result.occupation[final_time]

    assert torch.allclose(
        torch.tensor([0.4596] * num_qubits, dtype=dtype_f64), occupation, atol=1e-3
    )
    energy = result.energy[-1]

    assert torch.allclose(energy, torch.tensor(-53.4424, dtype=dtype_f64, device=device))

    energy_variance = result.energy_variance[final_time]

    assert torch.allclose(
        energy_variance,
        torch.tensor(267.6186, dtype=torch.float64, device="cpu"),
        rtol=1e-3,
    )

    energy_second_moment = result.energy_second_moment[final_time]

    assert torch.allclose(
        energy_second_moment,
        torch.tensor(3123.7050, dtype=torch.float64, device="cpu"),
    )


def test_end_to_end_pi_half_pulse() -> None:
    # π/2 pulse Blackman creates |ψ❭=(|0❭-1j|1❭)/sqrt(2)
    duration = 1000  # ns, so 1 μs
    area = math.pi / 2
    seq = pulser_blackman(duration, area)
    result = simulate(seq, dt=50)

    final_time = -1
    final_state = result.state[final_time]

    expected = torch.tensor([1, -1j], dtype=dtype) / math.sqrt(2)
    assert torch.allclose(final_state.data.cpu(), expected, atol=krylov_tolerance)


def test_end_to_end_pi_half_pulse_with_phase() -> None:
    # π/2 pulse Blackman creates |ψ❭=(|0❭-1j|1❭)/sqrt(2)
    # with a phase factor exp(-1j*duration*φ) = 1j
    duration = 1000  # ns, so 1 μs
    area = math.pi / 2
    phase = math.pi / 2
    seq = pulser_blackman(duration, area, phase=phase)
    result = simulate(seq, dt=50)
    final_time = -1

    final_state = result.state[final_time]
    # with the phase we expect |ψ❭=(|0❭+|1❭)/sqrt(2)
    expected = torch.tensor([1, 1], dtype=dtype) / math.sqrt(2)

    assert torch.allclose(final_state.data.cpu(), expected, atol=krylov_tolerance)


def test_initial_state() -> None:
    pulse = pulser.Pulse.ConstantAmplitude(
        0.0, pulser.waveforms.ConstantWaveform(10.0, 0.0), 0.0
    )
    natoms = 2
    reg = pulser.Register.rectangle(natoms, 1, spacing=1e10, prefix="q")
    seq = pulser.Sequence(reg, pulser.MockDevice)
    seq.declare_channel("ising_global", "rydberg_global")
    seq.add(pulse, "ising_global")  # do nothing in the pulse

    state = StateVector.from_state_amplitudes(
        eigenstates=("r", "g"), amplitudes={"r" * (natoms): 1.0}
    )
    assert state.norm() == approx(1.0)  # assert unit norm

    state_result = StateResult(evaluation_times=[1.0])
    config = SVConfig(observables=[state_result], initial_state=state)
    backend = SVBackend(seq, config=config)
    results = backend.run()
    # assert that the initial state was used by the emulator
    assert results.get_result(state_result, 1.0).inner(state).real == approx(1.0)
    # but that it's a copy
    assert results.get_result(state_result, 1.0) is not state


def test_initial_state_wrong_atmos_number() -> None:
    pulse = pulser.Pulse.ConstantAmplitude(
        0.0, pulser.waveforms.ConstantWaveform(10.0, 0.0), 0.0
    )
    natoms = 2
    reg = pulser.Register.rectangle(natoms, 1, spacing=1e10, prefix="q")
    seq = pulser.Sequence(reg, pulser.MockDevice)
    seq.declare_channel("ising_global", "rydberg_global")
    seq.add(pulse, "ising_global")  # do nothing in the pulse

    with pytest.raises(ValueError) as excinfo:
        state = StateVector.from_state_amplitudes(
            eigenstates=("r", "g"), amplitudes={"r" * (natoms + 1): 1.0}
        )
        state_result = StateResult(evaluation_times=[1.0])
        config = SVConfig(observables=[state_result], initial_state=state)
        backend = SVBackend(seq, config=config)
        _ = backend.run()
    assert (
        "Mismatch in number of atoms: initial state has "
        + f"{state.n_qudits} and the sequence has {natoms}"
    ) in str(excinfo.value)


def test_initial_state_with_den_matrix() -> None:
    pulse = pulser.Pulse.ConstantAmplitude(
        0.0, pulser.waveforms.ConstantWaveform(10.0, 0.0), 0.0
    )
    natoms = 5
    reg = pulser.Register.rectangle(natoms, 1, spacing=1e10, prefix="q")
    seq = pulser.Sequence(reg, pulser.MockDevice)
    seq.declare_channel("ising_global", "rydberg_global")
    seq.add(pulse, "ising_global")  # do nothing in the pulse

    state = DensityMatrix.from_state_amplitudes(
        eigenstates=("r", "g"), amplitudes={"r" * (natoms): 1.0}
    )
    state.data = state.data.to("cpu")
    assert state.data.trace() == approx(1.0)  # assert unit norm

    state_result = StateResult(evaluation_times=[1.0])
    noise_model = pulser.noise_model.NoiseModel(
        dephasing_rate=0.5,
    )
    config = SVConfig(
        observables=[state_result],
        initial_state=state,
        noise_model=noise_model,
        gpu=gpu,
    )
    backend = SVBackend(seq, config=config)
    results = backend.run()
    # assert that the initial state was used by the emulator

    assert torch.allclose(
        results.get_result(state_result, 1.0).data.cpu(), state.data.cpu(), atol=1e-8
    )

    assert results.get_result(state_result, 1.0) is not state


def test_initial_state_den_mat_wrong_atoms():
    pulse = pulser.Pulse.ConstantAmplitude(
        0.0, pulser.waveforms.ConstantWaveform(10.0, 0.0), 0.0
    )
    natoms = 5
    reg = pulser.Register.rectangle(natoms, 1, spacing=1e10, prefix="q")
    seq = pulser.Sequence(reg, pulser.MockDevice)
    seq.declare_channel("ising_global", "rydberg_global")
    seq.add(pulse, "ising_global")  # do nothing in the pulse

    state = DensityMatrix.from_state_amplitudes(
        eigenstates=("r", "g"), amplitudes={"r" * (natoms + 1): 1.0}
    )

    with pytest.raises(ValueError) as excinfo:
        state.data = state.data.to("cpu")

        state_result = StateResult(evaluation_times=[1.0])
        noise_model = pulser.noise_model.NoiseModel(
            dephasing_rate=0.5,
        )
        config = SVConfig(
            observables=[state_result],
            initial_state=state,
            noise_model=noise_model,
            gpu=gpu,
        )
        backend = SVBackend(seq, config=config)
        _ = backend.run()

    assert (
        "Mismatch in number of atoms: initial state has "
        + f"{state.n_qudits} and the sequence has {natoms}"
    ) in str(excinfo.value)


@pytest.mark.usefixtures("restore_rng_state")
def test_end_to_end_spontaneous_emission_rate() -> None:
    # sequence with spontaneous emission
    seed = 31415
    torch.manual_seed(seed)
    random.seed(0xDEADBEEF)

    total_time = 10000
    pulse = pulser.Pulse.ConstantAmplitude(
        0.0, pulser.waveforms.ConstantWaveform(total_time, 0.0), 0.0
    )
    natoms = 2
    reg = pulser.Register.rectangle(1, natoms, spacing=1e10, prefix="q")
    seq = pulser.Sequence(reg, pulser.MockDevice)
    seq.declare_channel("ising_global", "rydberg_global")
    seq.add(pulse, "ising_global")

    # emu-sv parameters
    dt = 100.0
    times = [1.0]
    eigenstate = ("r", "g")
    amplitudes = {"r" * natoms: 1.0}
    relaxation_rate = 0.1

    noise_model = pulser.noise_model.NoiseModel(relaxation_rate=relaxation_rate)

    initial_sv = StateVector.from_state_amplitudes(
        eigenstates=eigenstate, amplitudes=amplitudes
    )
    initial_state = DensityMatrix.from_state_vector(initial_sv)
    sv_config = SVConfig(
        initial_state=initial_state,
        dt=dt,
        krylov_tolerance=krylov_tolerance,
        observables=[
            StateResult(evaluation_times=times),
            BitStrings(evaluation_times=times, num_shots=1000),
            Occupation(evaluation_times=times),
        ],
        noise_model=noise_model,
        gpu=gpu,
        solver=Solver.LINDBLAD,
    )
    backend = SVBackend(seq, config=sv_config)
    result = backend.run()

    # pulser results [0.3678794421106907, 0.3678794421106907]
    expected_result = torch.tensor([0.3678] * natoms, dtype=torch.float64)

    assert torch.allclose(result.occupation[-1], expected_result, atol=1e-4)

    expected_counts = {"00": 380, "10": 223, "01": 246, "11": 151}
    assert expected_counts == result.bitstrings[-1]

    # pulser has similar results except upto a basis change
    # diagonal elements: array([0.13533544, 0.232544  , 0.232544  , 0.39957656])
    expected_state = torch.tensor(
        [
            [0.3996 + 0.0j, 0.0000 + 0.0j, 0.0000 + 0.0j, 0.0000 + 0.0j],
            [0.0000 + 0.0j, 0.2325 + 0.0j, 0.0000 + 0.0j, 0.0000 + 0.0j],
            [0.0000 + 0.0j, 0.0000 + 0.0j, 0.2325 + 0.0j, 0.0000 + 0.0j],
            [0.0000 + 0.0j, 0.0000 + 0.0j, 0.0000 + 0.0j, 0.1353 + 0.0j],
        ],
        dtype=dtype,
        device=device,
    )
    assert torch.allclose(result.state[-1].data, expected_state, atol=1e-4)

    sv_config_mc = SVConfig(
        initial_state=initial_sv,
        dt=dt,
        krylov_tolerance=1e-5,
        observables=[
            Occupation(evaluation_times=times),
        ],
        noise_model=noise_model,
        n_trajectories=10,
        gpu=gpu,
        solver=Solver.MONTECARLO,
    )
    backend_mc = SVBackend(seq, config=sv_config_mc)
    result_mc = backend_mc.run()

    # should converge to expected_result as sqrt(n_trajectories)
    # this convergence behaviour was tested manually by increasing n_trajectories
    # n_trajectories is kept small here for performance reasons
    expected_result_mc = torch.tensor([0.5, 0.2], dtype=torch.float64)
    assert torch.allclose(result_mc.occupation[-1], expected_result_mc, atol=1e-4)


@pytest.mark.usefixtures("restore_rng_state")
def test_end_to_end_random_effective_noise():
    seed = 31415
    torch.manual_seed(seed)
    random.seed(0xDEADBEEF)
    total_time = 1000
    pulse = pulser.Pulse.ConstantAmplitude(
        0.0, pulser.waveforms.ConstantWaveform(total_time, 0.0), 0.0
    )
    natoms = 2
    reg = pulser.Register.rectangle(1, natoms, spacing=8, prefix="q")
    seq = pulser.Sequence(reg, pulser.MockDevice)
    seq.declare_channel("ising_global", "rydberg_global")
    seq.add(pulse, "ising_global")

    # emu-sv parameters
    dt = 10.0
    times = [1.0]
    eigenstate = ("r", "g")
    amplitudes = {"r" * natoms: 1.0}
    effective_noise_rate = [30.0]
    effective_noise_ops = [torch.rand(2, 2, dtype=torch.float64, device="cpu")]
    noise_model = pulser.noise_model.NoiseModel(
        eff_noise_opers=effective_noise_ops,
        eff_noise_rates=effective_noise_rate,
    )

    initial_sv = StateVector.from_state_amplitudes(
        eigenstates=eigenstate, amplitudes=amplitudes
    )
    sv_config_mc = SVConfig(
        initial_state=initial_sv,
        dt=dt,
        observables=[
            Occupation(evaluation_times=times),
        ],
        noise_model=noise_model,
        n_trajectories=10,
        gpu=gpu,
        solver=Solver.MONTECARLO,
        log_level=100,
    )
    backend_mc = SVBackend(seq, config=sv_config_mc)
    result_mc = backend_mc.run()

    # should converge to the lindblad result as sqrt(n_trajectories)
    # this convergence behaviour was tested manually by increasing n_trajectories
    # n_trajectories is kept small here for performance reasons. The pinned value
    # is one realisation: the constant pulse is evolved as a single fused step, and
    # the jump times are located within JUMP_TIME_TOLERANCE_FRACTION * dt of the
    # exact ones, at points that depend on the bracketing interval (the chunks of the
    # jump search, see EvolveMonteCarlo). Such a shift can add or remove a jump near
    # the end of a trajectory, which shifts the random draws of all the following ones.
    assert torch.allclose(
        result_mc.occupation[-1],
        torch.tensor([0.8390, 0.8286], dtype=torch.float64),
        atol=1e-4,
    )


@pytest.mark.usefixtures("restore_rng_state")
def test_end_to_end_sv_afm_line_with_state_preparation_errors() -> None:
    torch.manual_seed(seed)
    random.seed(0xDEADBEEF)
    natoms = 4
    dt = 10.0
    state_prep_error = 0.1
    times = [1.0]
    total_time = 250  # bitstring at the end: "1111":1000
    pulse = pulser.Pulse.ConstantAmplitude(
        4 * 3.14151, pulser.waveforms.ConstantWaveform(total_time, 0.0), 0.0
    )

    reg = pulser.Register.rectangle(1, natoms, spacing=100, prefix="q")
    seq = pulser.Sequence(reg, pulser.MockDevice)
    seq.declare_channel("ising_global", "rydberg_global")
    seq.add(pulse, "ising_global")
    noise_model = pulser.noise_model.NoiseModel(
        state_prep_error=state_prep_error, runs=1, samples_per_run=1
    )
    sv_config = SVConfig(
        dt=dt,
        krylov_tolerance=krylov_tolerance,
        observables=[
            StateResult(evaluation_times=times),
            BitStrings(evaluation_times=times, num_shots=1000),
            Occupation(evaluation_times=times),
        ],
        noise_model=noise_model,
        gpu=gpu,
    )

    with patch(
        "pulser._hamiltonian_data.hamiltonian_data.np.random.uniform"
    ) as bad_atoms_mock:
        bad_atoms_mock.return_value = np.array([0.2, 0.3, 0.4, 0.08])

        backend = SVBackend(seq, config=sv_config)
        result = backend.run()

        final_state = result.state[-1]
        expected = StateVector.zero(natoms, gpu=gpu)
        expected.data[-2] = 1.0j  # |1110> state

        assert torch.allclose(
            final_state.data,
            expected.data,
            atol=math.sqrt(total_time / dt) * krylov_tolerance,
        )

        probabilities = result.bitstrings[-1]

    assert probabilities["1110"] == 1000

    with patch(
        "pulser._hamiltonian_data.hamiltonian_data.np.random.uniform"
    ) as bad_atoms_mock:
        bad_atoms_mock.return_value = np.array([0.2, 0.3, 0.08, 0.4])

        backend = SVBackend(seq, config=sv_config)
        result = backend.run()

        final_state = result.state[-1]
        expected = StateVector.zero(natoms, gpu=gpu)
        expected.data[-3] = 1.0j  # |1101> state

        assert torch.allclose(
            final_state.data,
            expected.data,
            atol=math.sqrt(total_time / dt) * krylov_tolerance,
        )

        probabilities = result.bitstrings[-1]

    assert probabilities["1101"] == 1000

    with patch(
        "pulser._hamiltonian_data.hamiltonian_data.np.random.uniform"
    ) as bad_atoms_mock:
        bad_atoms_mock.return_value = np.array([0.2, 0.08, 0.3, 0.4])

        backend = SVBackend(seq, config=sv_config)
        result = backend.run()

        final_state = result.state[-1]
        expected = StateVector.zero(natoms, gpu=gpu)
        expected.data[11] = 1.0j  # |1011> state

        assert torch.allclose(
            final_state.data,
            expected.data,
            atol=math.sqrt(total_time / dt) * krylov_tolerance,
        )

        probabilities = result.bitstrings[-1]

    assert probabilities["1011"] == 1000

    with patch(
        "pulser._hamiltonian_data.hamiltonian_data.np.random.uniform"
    ) as bad_atoms_mock:
        bad_atoms_mock.return_value = np.array([0.08, 0.2, 0.3, 0.4])

        backend = SVBackend(seq, config=sv_config)
        result = backend.run()

        final_state = result.state[-1]
        expected = StateVector.zero(natoms, gpu=gpu)
        expected.data[7] = 1.0j  # |0111> state

        assert torch.allclose(
            final_state.data,
            expected.data,
            atol=math.sqrt(total_time / dt) * krylov_tolerance,
        )

        probabilities = result.bitstrings[-1]

    assert probabilities["0111"] == 1000


@pytest.mark.usefixtures("restore_rng_state")
def test_end_to_end_1D_sv_measure_errors() -> None:
    torch.manual_seed(seed)
    random.seed(seed)
    num_qubits = 4

    # initial state with all atoms in |g> state
    reg = pulser.Register.rectangle(num_qubits, 1, spacing=100000, prefix="q")
    pulse = pulser.Pulse.ConstantPulse(100, 0.0, 0.0, 0.0)

    seq = pulser.Sequence(reg, pulser.MockDevice)
    seq.declare_channel("ising_global", "rydberg_global")
    seq.add(pulse, "ising_global")
    # false positive readout error
    result = simulate(
        seq,
        gpu=gpu,
        p_false_neg=0.0,
        p_false_pos=0.1,
        num_shots=10000,
        given_fidelity_state=False,
    )  # only run on cpu, bitstring sampling is device dependent

    final_time = -1  # seq.get_duration()
    bitstrings = result.bitstrings[final_time]

    assert bitstrings["1" * int(num_qubits)] == 1
    assert bitstrings["0" * int(num_qubits)] == 6534
    assert bitstrings["1000"] == 747
    assert bitstrings["0100"] == 719
    assert bitstrings["0010"] == 734
    assert bitstrings["0001"] == 732

    # initial state with all atoms in |r> state
    eigenstate = ("r", "g")
    amplitudes = {"r" * num_qubits: 1.0}
    initial_state = StateVector.from_state_amplitudes(
        eigenstates=eigenstate, amplitudes=amplitudes
    )
    # false negative readout error
    result = simulate(
        seq,
        gpu=gpu,
        initial_state=initial_state,
        p_false_neg=0.1,
        p_false_pos=0.0,
        num_shots=10000,
        given_fidelity_state=False,
    )

    final_time = -1
    bitstrings = result.bitstrings[final_time]

    assert bitstrings["1" * int(num_qubits)] == 6589
    assert bitstrings["0" * int(num_qubits)] == 1
    assert bitstrings["1110"] == 724
    assert bitstrings["1101"] == 766
    assert bitstrings["1011"] == 725
    assert bitstrings["0111"] == 725


@pytest.mark.usefixtures("restore_rng_state")
def test_end_to_end_1D_dense_mat_measure_errors() -> None:
    torch.manual_seed(seed)
    random.seed(seed)
    num_qubits = 4

    # initial state with all atoms in |g> state
    reg = pulser.Register.rectangle(num_qubits, 1, spacing=10000, prefix="q")
    pulse = pulser.Pulse.ConstantPulse(100, 0.0, 0.0, 0.0)

    seq = pulser.Sequence(reg, pulser.MockDevice)
    seq.declare_channel("ising_global", "rydberg_global")
    seq.add(pulse, "ising_global")
    # false positive readout error

    # we should add an effective noise model to the sequence in order to use the
    # density matrix solver
    noise_model = pulser.noise_model.NoiseModel(
        dephasing_rate=0.1, p_false_neg=0.0, p_false_pos=0.1
    )
    result = simulate_with_den_matrix(
        seq,
        gpu=gpu,
        num_shots=10000,
        given_fidelity_state=False,
        noise_model=noise_model,
    )  # only run on cpu, bitstring sampling is device dependent

    final_time = -1  # seq.get_duration()
    bitstrings = result.bitstrings[final_time]

    assert bitstrings["1" * int(num_qubits)] == 1
    assert bitstrings["0" * int(num_qubits)] == 6534
    assert bitstrings["1000"] == 747
    assert bitstrings["0100"] == 719
    assert bitstrings["0010"] == 734
    assert bitstrings["0001"] == 732

    # initial state with all atoms in |r> state
    eigenstate = ("r", "g")
    amplitudes = {"r" * num_qubits: 1.0}
    initial_state = DensityMatrix.from_state_amplitudes(
        eigenstates=eigenstate, amplitudes=amplitudes
    )
    # false negative readout error
    noise_model = pulser.noise_model.NoiseModel(
        dephasing_rate=0.1, p_false_neg=0.1, p_false_pos=0.0
    )
    result = simulate_with_den_matrix(
        seq,
        noise_model=noise_model,
        gpu=gpu,
        initial_state=initial_state,
        num_shots=10000,
        given_fidelity_state=False,
    )

    final_time = -1
    bitstrings = result.bitstrings[final_time]
    assert bitstrings["1" * int(num_qubits)] == 6589
    assert bitstrings["0" * int(num_qubits)] == 1
    assert bitstrings["1110"] == 724
    assert bitstrings["1101"] == 766
    assert bitstrings["1011"] == 725
    assert bitstrings["0111"] == 725


@pytest.mark.usefixtures("restore_rng_state")
def test_spam_bitstring_class() -> None:
    torch.manual_seed(seed)
    random.seed(seed)
    num_qubits = 4

    reg = pulser.Register.rectangle(num_qubits, 1, spacing=10, prefix="q")
    pulse = pulser.Pulse.ConstantPulse(1000, 0.0, 0.0, 0.0)

    seq = pulser.Sequence(reg, pulser.MockDevice)
    seq.declare_channel("ising_global", "rydberg_global")
    seq.add(pulse, "ising_global")
    with patch(
        "emu_sv.dense_state.apply_measurement_errors"
    ) as apply_measurement_errors_mock:
        bitstrings = MagicMock()
        apply_measurement_errors_mock.return_value = bitstrings

        results = simulate(seq, p_false_pos=0.0, p_false_neg=0.5)
        apply_measurement_errors_mock.assert_called_with(
            ANY, p_false_pos=0.0, p_false_neg=0.5
        )
        assert results.bitstrings[-1] is bitstrings
    with patch(
        "emu_sv.dense_state.apply_measurement_errors"
    ) as apply_measurement_errors_mock:
        bitstrings = MagicMock()
        apply_measurement_errors_mock.return_value = bitstrings
        noise_model = pulser.noise_model.NoiseModel(
            dephasing_rate=0.1, p_false_neg=0.5, p_false_pos=0.0
        )
        results = simulate_with_den_matrix(
            seq, p_false_pos=0.0, p_false_neg=0.5, noise_model=noise_model
        )
        apply_measurement_errors_mock.assert_called_with(
            ANY, p_false_pos=0.0, p_false_neg=0.5
        )
        assert results.bitstrings[-1] is bitstrings


def test_run_after_deserialize():
    reg = pulser.Register({"q0": (-5, 0), "q1": (5, 0)})

    seq = pulser.Sequence(reg, pulser.MockDevice)
    seq.declare_channel("rydberg_global", "rydberg_global")
    t = seq.declare_variable("t", dtype=int)

    amp_wf = pulser.BlackmanWaveform(t, np.pi)
    det_wf = pulser.RampWaveform(t, -5, 5)
    seq.add(pulser.Pulse(amp_wf, det_wf, 0), "rydberg_global")
    seq = seq.build(t=2000)

    fidelity_state = StateVector.from_state_amplitudes(
        eigenstates=("r", "g"), amplitudes={"rr": 1.0}
    )
    operations = [(1.0, [({"rg": 1.0, "gr": 1.0}, [0, 1])])]
    op_to_measure = DenseOperator.from_operator_repr(
        eigenstates=("r", "g"), n_qudits=2, operations=operations
    )
    fidelity = pulser.backend.Fidelity(state=fidelity_state, evaluation_times=[1.0])
    expectation = pulser.backend.Expectation(op_to_measure, evaluation_times=[1.0])
    mps_config = SVConfig(observables=[fidelity, expectation])
    config_string = mps_config.to_abstract_repr()
    config = SVConfig.from_abstract_repr(config_string)
    mps_bknd = SVBackend(seq, config=config)
    mps_results = mps_bknd.run()
    assert torch.allclose(
        mps_results.fidelity[-1], torch.tensor(0.1691, dtype=torch.float64), atol=1e-4
    )
    assert torch.allclose(
        mps_results.expectation[-1],
        torch.tensor(0.9728 + 0.0j, dtype=torch.torch.complex128),
        atol=1e-4,
    )


def test_sparse_expectation():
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

    eigenstates = ["r", "g"]
    op = [
        (1.0, [({"rr": 1.0}, list(range(num_qubits)))]),
        (2.0, [({"gr": 1.0, "rg": 1.0}, list(range(num_qubits)))]),
    ]
    dense = DenseOperator.from_operator_repr(
        n_qudits=num_qubits, eigenstates=eigenstates, operations=op
    )
    sparse = SparseOperator.from_operator_repr(
        n_qudits=num_qubits, eigenstates=eigenstates, operations=op
    )
    evaluation_times = [0.25, 0.5, 0.75, 1.0]
    dense_expectation = Expectation(
        operator=dense, evaluation_times=evaluation_times, tag_suffix="dense"
    )
    sparse_expectation = Expectation(
        operator=sparse, evaluation_times=evaluation_times, tag_suffix="sparse"
    )
    config = SVConfig(observables=[dense_expectation, sparse_expectation])
    backend = SVBackend(seq, config=config)
    results = backend.run()
    for i in range(len(evaluation_times)):
        assert torch.allclose(results.expectation_sparse[i], results.expectation_dense[i])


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

    sv_config = SVConfig(dt=dt, observables=obs, log_level=logging.WARN)
    sv_backend = SVBackend(seq, config=sv_config)
    sv_results = sv_backend.run()

    sv_occ_t = sv_results.get_result_times(occ)
    expected = [0.0, 0.3333333333333333, 1.0]

    assert np.allclose(sv_occ_t, expected), f"\nsv = {sv_occ_t}, \nq = {expected}"


def test_trajectories():
    reg = pulser.Register({"q0": [-1e5, 0], "q1": [1e5, 0], "q2": [0, 1e5]})
    seq = pulser.Sequence(reg, pulser.MockDevice)
    seq.declare_channel("ryd", "rydberg_global")
    seq.add(
        pulser.Pulse.ConstantDetuning(pulser.BlackmanWaveform(100, torch.pi), 0.0, 0.0),
        "ryd",
    )

    occup = Occupation(evaluation_times=[1.0])

    sv_config = SVConfig(
        observables=(occup,),
        log_level=logging.WARN,
        n_trajectories=3,
        noise_model=pulser.NoiseModel(state_prep_error=1 / 3),
    )
    with patch(
        "pulser._hamiltonian_data.hamiltonian_data.np.random.uniform"
    ) as bad_atoms_mock:
        bad_atoms_mock.side_effect = [
            np.array([0.1, 0.5, 0.6]),
            np.array([0.5, 0.1, 0.6]),
            np.array([0.5, 0.6, 0.1]),
        ]
        sv_backend = SVBackend(seq, config=sv_config)
        sv_results = sv_backend.run()

    assert torch.allclose(
        sv_results.occupation[-1], torch.ones(3, dtype=torch.float64) * 0.6667, atol=1e-4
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

    config = SVConfig(
        observables=observables,
        noise_model=noise_model,
    )
    backend = SVBackend(seq, config=config)
    result = backend.run()

    assert torch.isreal(result.energy[0])


def test_observable_tensors_on_wrong_device():
    if not torch.cuda.is_available():
        pytest.skip("This test needs a GPU with CUDA installed")

    seq = pulser.Sequence(pulser.Register({"q0": (0, 0)}), pulser.MockDevice)
    seq.declare_channel("ch", "rydberg_global")
    seq.add(pulser.Pulse.ConstantPulse(100, 1.0, 0.0, 0.0), "ch")

    # both are created on the gpu, while the simulation runs on the cpu
    n = SVConfig.operator_type.from_operator_repr(
        eigenstates=("r", "g"), n_qudits=1, operations=[(1.0, [({"rr": 1.0}, [0])])]
    )
    state = SVConfig.state_type.from_state_amplitudes(
        eigenstates=("r", "g"), amplitudes={"r": 1.0}
    )

    config = SVConfig(
        observables=[
            Expectation(n, evaluation_times=[1.0]),
            Fidelity(state, evaluation_times=[1.0]),
        ],
        gpu=False,
    )
    results = SVBackend(seq, config=config).run()  # this shouldn't error

    excited_population = math.sin(0.05) ** 2  # Ω * t / 2 = 1.0 rad/µs * 0.1 µs / 2
    assert results.expectation[0].item().real == approx(excited_population, abs=1e-10)
    assert results.fidelity[0].item() == approx(excited_population, abs=1e-10)


@pytest.mark.usefixtures("restore_rng_state")
def test_end_to_end_monte_carlo_chebyshev_matches_lanczos():
    """
    Monte Carlo trajectories with the Chebyshev exponentiator (non-Hermitian
    H - iΓ) reproduce the Lanczos ones: with identical seeds and a tight
    tolerance, the jump decisions and the norms agree. The relaxation rate is
    high enough that jumps do occur, so the Brent root finder also steps
    backwards in time (dt < 0).
    """
    from emu_sv import Exponentiator

    total_time = 500
    natoms = 3
    pulse = pulser.Pulse.ConstantAmplitude(
        2 * math.pi, pulser.waveforms.ConstantWaveform(total_time, 0.0), 0.0
    )
    reg = pulser.Register.rectangle(1, natoms, spacing=8, prefix="q")
    seq = pulser.Sequence(reg, pulser.MockDevice)
    seq.declare_channel("ising_global", "rydberg_global")
    seq.add(pulse, "ising_global")

    noise_model = pulser.noise_model.NoiseModel(relaxation_rate=4.0)
    times = [1.0]

    def run(exponentiator: Exponentiator) -> torch.Tensor:
        torch.manual_seed(1337)
        random.seed(0xDEADBEEF)
        config = SVConfig(
            dt=10,
            krylov_tolerance=1e-10,
            observables=[Occupation(evaluation_times=times)],
            noise_model=noise_model,
            n_trajectories=5,
            solver=Solver.MONTECARLO,
            exponentiator=exponentiator,
            log_level=100,
        )
        result = SVBackend(seq, config=config).run()
        occupation = result.occupation[-1]
        assert isinstance(occupation, torch.Tensor)
        return occupation

    expected = run(Exponentiator.LANCZOS)
    occupation = run(Exponentiator.CHEBYSHEV)
    # jump times are only located to JUMP_TIME_TOLERANCE_FRACTION * dt = 1 ns, and
    # within that window the methods converge to different points, so the
    # trajectories agree to ~1e-4, not to the krylov_tolerance
    assert torch.allclose(occupation, expected, atol=2e-3)


@pytest.mark.usefixtures("restore_rng_state")
def test_end_to_end_monte_carlo_batches() -> None:
    """
    Monte Carlo trajectories run in batches (`mc_batch_size`) sample the same
    distribution as one by one. Amplitude and detuning noise give every trajectory
    its own Hamiltonian, so the rows of a batch differ; relaxation and dephasing
    make them jump. 120 trajectories in batches of 16 leave a last batch of 8.
    """
    from emu_base import PulserData
    from emu_sv.sv_backend_impl import SVBackendImpl, run_monte_carlo_batch

    natoms, n_traj, batch_size = 3, 120, 16
    pulse = pulser.Pulse.ConstantAmplitude(
        2 * math.pi, pulser.waveforms.ConstantWaveform(500, 1.0), 0.0
    )
    reg = pulser.Register.rectangle(1, natoms, spacing=7, prefix="q")
    seq = pulser.Sequence(reg, pulser.MockDevice)
    seq.declare_channel("ising_global", "rydberg_global")
    seq.add(pulse, "ising_global")
    noise_model = pulser.noise_model.NoiseModel(
        relaxation_rate=1.0, dephasing_rate=1.0, amp_sigma=0.1, detuning_sigma=0.5
    )

    class RowOccupation(Occupation):
        """Not exactly `Occupation`: evaluated row by row, unlike in a block."""

    def config(mc_batch_size: int) -> SVConfig:
        return SVConfig(
            dt=10,
            observables=[
                Occupation(evaluation_times=[0.5, 1.0]),
                RowOccupation(evaluation_times=[0.5, 1.0], tag_suffix="rows"),
                Energy(evaluation_times=[1.0]),
            ],
            noise_model=noise_model,
            n_trajectories=n_traj,
            mc_batch_size=mc_batch_size,
            gpu=False,
            log_level=100,
        )

    def seed() -> None:
        random.seed(5)
        np.random.seed(5)
        torch.manual_seed(5)

    def trajectories(mc_batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        seed()
        cfg = config(mc_batch_size)
        data = PulserData(sequence=seq, config=cfg, dt=cfg.dt).get_sequences()
        results, batch = [], []  # built batch by batch, as SVBackend.run does
        for sequence_data in data:
            batch.append(SVBackendImpl(cfg, sequence_data))
            if len(batch) == mc_batch_size:
                results += (
                    run_monte_carlo_batch(batch) if batch[1:] else [batch[0]._run()]
                )
                batch = []
        results += run_monte_carlo_batch(batch) if batch else []
        occupations = torch.stack([torch.stack(r.occupation) for r in results])
        for r in results:  # occupations of the block and of each row agree
            rows = torch.stack(r.occupation_rows)
            assert torch.allclose(rows, torch.stack(r.occupation), atol=1e-12)
        energies = torch.tensor([r.energy[-1] for r in results])
        return occupations, energies

    batched = trajectories(batch_size)
    for one_by_one, in_batches in zip(trajectories(1), batched):
        error = (one_by_one.var(0) / n_traj + in_batches.var(0) / n_traj).sqrt()
        assert ((one_by_one.mean(0) - in_batches.mean(0)).abs() <= 4 * error).all()

    seed()
    result = SVBackend(seq, config=config(batch_size)).run()
    assert torch.allclose(torch.stack(result.occupation), batched[0].mean(0))
    assert result.energy[-1] == approx(batched[1].mean().item())


@pytest.mark.usefixtures("restore_rng_state")
@pytest.mark.parametrize("detuning_sigma", [0.0, 0.5])
def test_monte_carlo_batches_with_bad_atoms(detuning_sigma: float) -> None:
    """
    Bad atoms are not simulated, so trajectories differ in size and in which atoms
    they simulate, and may simulate none. Batches give the results of one by one, here
    without randomness: the noise is too weak for a jump. With `detuning_sigma`, each
    trajectory has its own Hamiltonian.
    """
    from emu_sv.sv_backend_impl import run_monte_carlo_batch

    pulse = pulser.Pulse.ConstantAmplitude(
        2 * math.pi, pulser.waveforms.ConstantWaveform(200, 1.0), 0.3
    )
    seq = pulser.Sequence(
        pulser.Register.rectangle(1, 3, spacing=7, prefix="q"), pulser.MockDevice
    )
    seq.declare_channel("ising_global", "rydberg_global")
    seq.add(pulse, "ising_global")

    def run(mc_batch_size: int) -> Results:
        random.seed(5)
        np.random.seed(5)
        torch.manual_seed(5)
        config = SVConfig(
            dt=10,
            observables=[
                Occupation(evaluation_times=[0.5, 1.0]),
                CorrelationMatrix(evaluation_times=[1.0]),
                Energy(evaluation_times=[1.0]),
            ],
            noise_model=pulser.noise_model.NoiseModel(
                relaxation_rate=1e-12,
                state_prep_error=0.5,
                detuning_sigma=detuning_sigma,
            ),
            n_trajectories=40,
            solver=Solver.MONTECARLO,
            mc_batch_size=mc_batch_size,
            gpu=False,
            log_level=100,
        )
        return SVBackend(seq, config=config).run()

    expected = run(1)
    with patch(
        "emu_sv.sv_backend.run_monte_carlo_batch", wraps=run_monte_carlo_batch
    ) as batch:
        result = run(4)
    sizes = [{impl.n_simulated for impl in c.args[0]} for c in batch.call_args_list]
    assert set().union(*sizes) == {1, 2, 3}  # and all atoms bad: not in a batch
    for tag in ("occupation", "correlation_matrix", "energy"):
        for value, reference in zip(getattr(result, tag), getattr(expected, tag)):
            assert torch.allclose(
                torch.as_tensor(value), torch.as_tensor(reference), atol=1e-9
            ), tag


def test_monte_carlo_batch_stored_states_own_their_memory() -> None:
    """
    `StateResult` deep-copies the state, and the copy of a view has the storage of its
    whole base: a stored state must not carry the other rows of its batch. The noise is
    too weak to change the norm, or normalising the state would make a new one.
    """
    from emu_base import PulserData
    from emu_sv.sv_backend_impl import SVBackendImpl, run_monte_carlo_batch

    pulse = pulser.Pulse.ConstantAmplitude(
        2 * math.pi, pulser.waveforms.ConstantWaveform(100, 0.0), 0.0
    )
    seq = pulser.Sequence(
        pulser.Register.rectangle(1, 2, spacing=7, prefix="q"), pulser.MockDevice
    )
    seq.declare_channel("ising_global", "rydberg_global")
    seq.add(pulse, "ising_global")
    config = SVConfig(
        dt=10,
        observables=[StateResult(evaluation_times=[0.0, 0.5, 1.0])],
        noise_model=pulser.noise_model.NoiseModel(relaxation_rate=1e-12),
        n_trajectories=4,
        solver=Solver.MONTECARLO,
        gpu=False,
        log_level=100,
    )
    data = PulserData(sequence=seq, config=config, dt=config.dt).get_sequences()
    results = run_monte_carlo_batch([SVBackendImpl(config, d) for d in data])
    states = [state.data for result in results for state in result.state]
    assert len(states) == 4 * 3
    for state in states:
        assert state.untyped_storage().nbytes() == state.numel() * state.element_size()


def test_monte_carlo_batch_capped_at_one_row_stays_batched() -> None:
    """
    A memory cap of one row runs one-row batches, not the one-by-one path; above
    MC_BATCH_MAX_QUBITS, the trajectories run one by one.
    """
    from emu_sv.sv_backend_impl import run_monte_carlo_batch

    pulse = pulser.Pulse.ConstantAmplitude(
        2 * math.pi, pulser.waveforms.ConstantWaveform(100, 0.0), 0.0
    )
    seq = pulser.Sequence(
        pulser.Register.rectangle(1, 2, spacing=7, prefix="q"), pulser.MockDevice
    )
    seq.declare_channel("ising_global", "rydberg_global")
    seq.add(pulse, "ising_global")

    config = SVConfig(
        dt=10,
        observables=[Occupation(evaluation_times=[1.0])],
        noise_model=pulser.noise_model.NoiseModel(relaxation_rate=1.0),
        n_trajectories=3,
        solver=Solver.MONTECARLO,
        mc_batch_size=4,
        gpu=False,
        log_level=100,
    )

    with (
        patch("emu_sv.sv_backend.mc_batch_rows", return_value=1),
        patch.object(SVBackend, "_run_from_sequence_data", side_effect=AssertionError),
        patch(
            "emu_sv.sv_backend.run_monte_carlo_batch", wraps=run_monte_carlo_batch
        ) as batch,
    ):
        SVBackend(seq, config=config).run()
    assert batch.call_count == 3
    with (
        patch("emu_sv.sv_backend.MC_BATCH_MAX_QUBITS", 1),  # 2 atoms > 1
        patch("emu_sv.sv_backend.run_monte_carlo_batch") as batch,
    ):
        SVBackend(seq, config=config).run()
    batch.assert_not_called()
