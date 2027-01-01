# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Multi-language acceleration package
"""Multi-language acceleration chain.

Implements the acceleration rule of ``docs/language_policy.md``:
every compute function may have one or more acceleration backends
(Rust, Julia, Go, Mojo) with the *measured fastest* at the top of the
fallback chain. Python is always the final fallback.

Current tiers shipped from this package:

* :mod:`.julia` — Julia bindings via ``juliacall``. Activated on first
  successful import; the first Julia call incurs a one-off JIT cost
  (~20 s) that amortises across the process lifetime.

Tiers that exist elsewhere in the repo:

* Rust is shipped via the ``scpn_quantum_engine`` PyO3 wheel at the
  repo root; the dispatchers in this package forward to it by name.

Tiers tracked as future work (empty modules not shipped until a
compute-module actually needs them):

* ``.go`` — for standalone fan-out daemons, tracked under
  ``hardware/async_runner.py`` follow-ups.
* ``.mojo`` — for GPU / MLIR hot paths, not yet relevant at the
  qubit-counts we run today.
"""

from __future__ import annotations

from .daido_mean_field import (
    daido_mean_field_force,
    daido_mean_field_jacobian,
    last_daido_mean_field_force_tier_used,
    last_daido_mean_field_jacobian_tier_used,
)
from .daido_observables import (
    daido_order_parameter,
    daido_order_parameter_gradient,
    daido_order_parameter_hessian,
    last_daido_gradient_tier_used,
    last_daido_hessian_tier_used,
    last_daido_tier_used,
)
from .daido_phase import (
    daido_mode_phase,
    daido_mode_phase_gradient,
    daido_mode_phase_hessian,
    last_daido_mode_phase_gradient_tier_used,
    last_daido_mode_phase_hessian_tier_used,
    last_daido_mode_phase_tier_used,
)
from .decaying_kuramoto import (
    DecayingKuramotoCoupling,
    RecordedKuramotoRun,
    decaying_kuramoto_dopri,
    decaying_kuramoto_force,
    decaying_kuramoto_rk4,
)
from .diff_kuramoto_adaptive import (
    AdaptiveGradients,
    adaptive_state_sensitivity,
    adaptive_terminal_value_and_grad,
)
from .diff_kuramoto_delay_sensitivity import (
    delayed_delay_gradient,
    delayed_delay_sensitivity,
)
from .diff_kuramoto_delayed import (
    DelayedGradients,
    delayed_phase_sensitivity,
    delayed_terminal_value_and_grad,
)
from .diff_kuramoto_dopri import (
    DopriTrajectory,
    kuramoto_dopri_trajectory,
    kuramoto_dopri_vjp,
    last_kuramoto_dopri_trajectory_tier_used,
)
from .diff_kuramoto_euler import (
    kuramoto_euler_trajectory,
    kuramoto_euler_vjp,
    last_kuramoto_euler_trajectory_tier_used,
    last_kuramoto_euler_vjp_tier_used,
)
from .diff_kuramoto_inertial import (
    InertialGradients,
    inertial_state_sensitivity,
    inertial_terminal_value_and_grad,
)
from .diff_kuramoto_mpc_kkt import (
    MpcOptimumSensitivity,
    jax_mpc_optimum,
    mpc_optimum_parameter_sensitivity,
    mpc_plan_energy_gradient,
)
from .diff_kuramoto_noisy import (
    EXPECTATION_ESTIMAND,
    NoisyExpectationEstimate,
    NoisyGradients,
    noisy_expectation_value_and_grad,
    noisy_phase_sensitivity,
    noisy_terminal_value_and_grad,
)
from .diff_kuramoto_rk4 import (
    kuramoto_rk4_trajectory,
    kuramoto_rk4_vjp,
    last_kuramoto_rk4_trajectory_tier_used,
    last_kuramoto_rk4_vjp_tier_used,
)
from .dispatcher import (
    MultiLangDispatcher,
    available_tiers,
    dispatch,
)
from .formal_neural_lyapunov import (
    FormalLyapunovCertificate,
    LyapunovLipschitzBounds,
    formally_certify_neural_lyapunov,
    neural_lyapunov_lipschitz_bounds,
)
from .jax_kuramoto import (
    jax_kuramoto_rk4_ensemble,
    jax_kuramoto_rk4_ensemble_gradient,
    jax_kuramoto_rk4_gradient,
    jax_kuramoto_rk4_trajectory,
)
from .jax_kuramoto_delayed import (
    jax_kuramoto_delayed_ensemble,
    jax_kuramoto_delayed_ensemble_gradient,
    jax_kuramoto_delayed_gradient,
    jax_kuramoto_delayed_hessian_vector_product,
    jax_kuramoto_delayed_trajectory,
)
from .jax_kuramoto_integrators import (
    jax_kuramoto_dopri_trajectory,
    jax_kuramoto_euler_trajectory,
    jax_networked_inertial_trajectory,
    jax_networked_noisy_trajectory,
    jax_networked_symplectic_inertial_trajectory,
)
from .jax_kuramoto_mpc import (
    MpcControlGradients,
    RecedingHorizonResult,
    jax_mpc_control_value_and_grad,
    jax_mpc_horizon_control,
    receding_horizon_control,
)
from .kuramoto_adaptive import (
    AdaptivePhaseForce,
    AdaptiveTrajectory,
    PlasticityRule,
    adaptive_vector_field,
    hebbian_adaptive_jacobian,
    hebbian_coupling_equilibrium,
    hebbian_plasticity_rate,
    integrate_adaptive_kuramoto,
)
from .kuramoto_basin_stability import (
    BasinStabilityEstimate,
    synchronisation_basin_stability,
)
from .kuramoto_bayesian_inference import (
    IDENTIFIABILITY_PRIOR_RATIO,
    NOISE_FREE_RATIO,
    DynamicalBayesianPosterior,
    HeldOutEvaluation,
    InverseProblemSplit,
    TimeVaryingCouplingHistory,
    evaluate_held_out,
    fit_with_held_out,
    infer_network_bayesian,
    track_time_varying_coupling,
)
from .kuramoto_chimera import (
    ChimeraDiagnostics,
    chimera_diagnostics,
    chimera_index,
    chimera_index_gradient,
    community_metastability,
    community_order_parameters,
    metastability_index,
    metastability_index_gradient,
)
from .kuramoto_clusters import (
    ClusterPartition,
    cluster_count,
    cluster_partition,
    phase_clusters,
)
from .kuramoto_coherence_matrix import (
    coherence_matrix,
    coherence_spectrum,
    leading_coherence_eigenvector,
    mean_coherence_matrix,
    phase_locking_matrix,
)
from .kuramoto_collective_control import (
    CollectiveControlGradients,
    ForcedCollectiveTrajectory,
    collective_control_value_and_grad,
    integrate_forced_collective,
    optimise_collective_forcing,
)
from .kuramoto_control import (
    TerminalObjective,
    coherence_objective,
    interaction_energy_objective,
    phase_target_objective,
    synchronisation_value_and_grad,
    terminal_objective_value,
    terminal_objective_value_and_grad,
)
from .kuramoto_coordinated_reset import (
    CoordinatedResetGradients,
    CoordinatedResetTrajectory,
    coordinated_reset_phases,
    coordinated_reset_sites,
    coordinated_reset_terminal_value_and_grad,
    integrate_coordinated_reset,
)
from .kuramoto_coupling_design import (
    CouplingDesignResult,
    CouplingProjection,
    design_synchronising_coupling,
    optimise_coupling,
    symmetric_nonnegative_projection,
)
from .kuramoto_coupling_function_inference import (
    CouplingFunctionEstimate,
    CouplingFunctionGradients,
    coupling_function_trajectory_value_and_grad,
    coupling_function_value,
    infer_coupling_function,
    refine_coupling_function,
)
from .kuramoto_critical_coupling import (
    critical_coupling,
    gaussian_critical_coupling,
    gaussian_density,
    lorentzian_critical_coupling,
    lorentzian_density,
    lorentzian_order_parameter,
    synchronised_order_parameter,
)
from .kuramoto_delayed import (
    DelayedForce,
    DelayedTrajectory,
    delayed_mean_field_force,
    delayed_networked_force,
    integrate_delayed_kuramoto,
)
from .kuramoto_delayed_mean_field import (
    is_synchronised_branch_stable,
    stable_synchronised_frequencies,
    synchronised_branch_stability,
    synchronised_frequency_residual,
    synchronised_frequency_roots,
)
from .kuramoto_energy import (
    kuramoto_interaction_energy,
    kuramoto_interaction_energy_gradient,
    kuramoto_interaction_energy_hessian,
    last_kuramoto_interaction_energy_gradient_tier_used,
    last_kuramoto_interaction_energy_hessian_tier_used,
    last_kuramoto_interaction_energy_tier_used,
)
from .kuramoto_explosive_continuation import (
    ContinuationBranch,
    HysteresisLoop,
    MeanFieldForce,
    continuation_sweep,
    hysteresis_loop,
    triadic_hysteresis_loop,
)
from .kuramoto_frequency_order import (
    FrequencyOrder,
    effective_frequencies,
    frequency_locked_fraction,
    frequency_order_diagnostics,
    frequency_synchronisation_index,
    frequency_synchronisation_index_gradient,
)
from .kuramoto_heterogeneous import (
    CouplingTerm,
    heterogeneous_force,
    heterogeneous_force_components,
    heterogeneous_jacobian,
    hyperedge_term,
    pairwise_term,
    simplex_mean_field_term,
)
from .kuramoto_higher_order_watanabe_strogatz import (
    HigherOrderWatanabeStrogatzTrajectory,
    integrate_higher_order_watanabe_strogatz,
)
from .kuramoto_hyperedge import (
    hyperedge_force,
    hyperedge_jacobian,
)
from .kuramoto_inertial import (
    InertialTrajectory,
    PhaseForce,
    PhaseJacobian,
    PhasePotential,
    inertial_energy,
    inertial_jacobian,
    inertial_vector_field,
    integrate_inertial,
)
from .kuramoto_lyapunov import (
    lyapunov_spectrum,
    maximal_lyapunov_exponent,
)
from .kuramoto_mean_field import (
    last_mean_field_force_tier_used,
    last_mean_field_jacobian_tier_used,
    mean_field_force,
    mean_field_jacobian,
)
from .kuramoto_network_control import (
    ControlDisturbance,
    ControlledNetworkTrajectory,
    ControlRobustnessReport,
    DisturbedControlOutcome,
    NetworkControlGradients,
    evaluate_control_under_disturbances,
    integrate_controlled_network,
    network_control_value_and_grad,
    optimise_network_control,
)
from .kuramoto_networkx_interop import (
    GraphLike,
    coupling_from_networkx,
    graph_from_networked_coupling,
)
from .kuramoto_noisy import (
    NoisyKuramotoRun,
    StochasticForce,
    integrate_noisy_kuramoto,
    noisy_kuramoto_step,
)
from .kuramoto_noisy_mean_field import (
    FrequencyDensity,
    lorentzian_noisy_critical_coupling,
    noisy_critical_coupling,
    noisy_stationary_order_parameter,
)
from .kuramoto_ott_antonsen import (
    ott_antonsen_field,
    ott_antonsen_order_parameter,
    ott_antonsen_steady_state,
    ott_antonsen_terminal_order_parameter_value_and_grad,
    ott_antonsen_trajectory,
)
from .kuramoto_parameter_sweep import (
    KuramotoParameterGrid,
    Observable,
    ParameterSweepResult,
    frequency_spread,
    mean_order_parameter,
    metastability,
    sweep_parameter_grid,
    terminal_order_parameter,
)
from .kuramoto_phase_information import (
    mutual_information_matrix,
    normalised_phase_entropy,
    pairwise_mutual_information,
    phase_entropy,
    phase_entropy_series,
)
from .kuramoto_pinning_control import (
    PinningDesignResult,
    design_pinning,
    pinning_coherence_value,
    pinning_coherence_value_and_grad,
)
from .kuramoto_policy_learning import (
    DesynchronisingPolicy,
    PolicyRolloutGradients,
    learn_desynchronising_policy,
    policy_rollout_value_and_grad,
)
from .kuramoto_pseudo_arclength import (
    PseudoArclengthBranch,
    pseudo_arclength_continuation,
)
from .kuramoto_qif_mean_field import (
    QifMeanFieldGradients,
    QifMeanFieldTrajectory,
    integrate_qif_mean_field,
    kuramoto_order_parameter_from_macro,
    macro_from_kuramoto_order_parameter,
    qif_mean_field_fixed_point,
    qif_mean_field_jacobian,
    qif_mean_field_rates,
    qif_mean_field_terminal_value_and_grad,
    qif_potential_from_theta,
    theta_from_qif_potential,
)
from .kuramoto_ring_basins import (
    BasinEstimate,
    estimate_ring_basins,
    is_twisted_state_stable,
    ring_coupling_matrix,
    twisted_state,
    twisted_state_eigenvalues,
    winding_number,
)
from .kuramoto_saddle_node import (
    SaddleNodePoint,
    fold_defining_jacobian,
    fold_defining_residual,
    locate_saddle_node,
)
from .kuramoto_scipy_interop import (
    KuramotoIvpSolution,
    kuramoto_ode_jacobian,
    kuramoto_ode_rhs,
    solve_kuramoto_ivp,
)
from .kuramoto_sdre_control import (
    integrate_sdre_controlled_kuramoto,
    kuramoto_sdre_gain,
    sdre_control_input,
)
from .kuramoto_simplex_mean_field import (
    simplex_mean_field_force,
    simplex_mean_field_jacobian,
)
from .kuramoto_sklearn_estimators import (
    CouplingFunctionEstimator,
    SparseDynamicsEstimator,
)
from .kuramoto_sparse_identification import (
    SparseDynamicsModel,
    discover_phase_dynamics,
)
from .kuramoto_stability_spectrum import (
    StabilitySpectrum,
    is_synchronisation_stable,
    stability_spectrum,
    synchronisation_rate,
)
from .kuramoto_symplectic_inertial import integrate_symplectic_inertial
from .kuramoto_system import (
    KuramotoParameters,
    KuramotoSystem,
    mean_field_phase_rule,
    mean_field_phase_rule_jacobian,
    networked_phase_rule,
    networked_phase_rule_jacobian,
)
from .kuramoto_system_id import (
    SystemIdentificationResult,
    learn_coupling,
    trajectory_match_value,
    trajectory_match_value_and_grad,
)
from .kuramoto_visualisation import (
    chimera_snapshot,
    network_phase_embedding,
    order_parameter_timeseries,
    phase_raster,
)
from .kuramoto_watanabe_strogatz import (
    WatanabeStrogatzTrajectory,
    integrate_watanabe_strogatz,
    watanabe_strogatz_constants,
    watanabe_strogatz_invariant,
    watanabe_strogatz_order_parameter,
    watanabe_strogatz_phases,
)
from .local_order import (
    last_local_order_parameter_jacobian_tier_used,
    last_local_order_parameter_tier_used,
    local_order_parameter,
    local_order_parameter_jacobian,
)
from .local_phase import (
    last_local_mean_phase_jacobian_tier_used,
    last_local_mean_phase_tier_used,
    local_mean_phase,
    local_mean_phase_jacobian,
)
from .mean_phase_observables import (
    last_mean_phase_gradient_tier_used,
    last_mean_phase_hessian_tier_used,
    last_mean_phase_tier_used,
    mean_phase,
    mean_phase_gradient,
    mean_phase_hessian,
)
from .multiplex_kuramoto import (
    MultiplexTrajectory,
    integrate_multiplex,
    interlayer_synchronisation,
    layer_order_parameters,
    multiplex_field,
    multiplex_jacobian,
)
from .multiplex_master_stability import (
    MultiplexSynchronisationStability,
    master_stability_function,
    multiplex_synchronisation_stability,
)
from .networked_delayed import (
    last_networked_delayed_trajectory_tier_used,
    networked_delayed_trajectory,
)
from .networked_inertial import (
    last_networked_inertial_trajectory_tier_used,
    networked_inertial_trajectory,
)
from .networked_kuramoto import (
    last_networked_kuramoto_force_tier_used,
    last_networked_kuramoto_jacobian_tier_used,
    networked_kuramoto_force,
    networked_kuramoto_jacobian,
)
from .networked_noisy import (
    last_networked_noisy_trajectory_tier_used,
    networked_noisy_trajectory,
)
from .networked_symplectic_inertial import (
    last_networked_symplectic_inertial_trajectory_tier_used,
    networked_symplectic_inertial_trajectory,
)
from .neural_lyapunov_certificate import (
    LyapunovCertificateReport,
    LyapunovCounterexample,
    NeuralLyapunovCertificate,
    certify_neural_lyapunov,
    falsify_neural_lyapunov,
    fit_neural_lyapunov_certificate,
    neural_lyapunov_decrease,
    neural_lyapunov_value,
)
from .order_parameter_observables import (
    last_gradient_tier_used,
    last_hessian_tier_used,
    last_tier_used,
    order_parameter,
    order_parameter_gradient,
    order_parameter_hessian,
)
from .oscillator_ising_machine import (
    OscillatorIsingTrajectory,
    cut_value,
    integrate_oscillator_ising_machine,
    ising_hamiltonian,
    ising_spins,
    oscillator_ising_energy,
    oscillator_ising_field,
)
from .permutation_significance import (
    PermutationSignificanceResult,
    permutation_significance_test,
)
from .quantum_synchronisation import (
    QuantumVanDerPolTrajectory,
    coherent_amplitude,
    integrate_quantum_vanderpol,
    mean_photon_number,
    phase_distribution,
    phase_synchronisation,
    vacuum_state,
)
from .sakaguchi_kuramoto import (
    last_sakaguchi_force_tier_used,
    last_sakaguchi_jacobian_tier_used,
    sakaguchi_force,
    sakaguchi_jacobian,
)
from .sakaguchi_mean_field import (
    last_sakaguchi_mean_field_force_tier_used,
    last_sakaguchi_mean_field_jacobian_tier_used,
    sakaguchi_mean_field_force,
    sakaguchi_mean_field_jacobian,
)
from .sparse_kuramoto import (
    SparseExecutionReport,
    SparseKuramotoCoupling,
    SparseStorageReport,
    ring_sparse_coupling,
    sparse_coupling_from_edges,
    sparse_coupling_from_scipy,
    sparse_kuramoto_euler_trajectory,
    sparse_kuramoto_execution_report,
    sparse_kuramoto_rk4_trajectory,
    sparse_networked_kuramoto_force,
)
from .stuart_landau import (
    StuartLandauTrajectory,
    amplitudes,
    integrate_stuart_landau,
    is_oscillation_death,
    stuart_landau_field,
    stuart_landau_jacobian,
    stuart_landau_order_parameter,
)
from .surrogate_kuramoto_mpc import (
    SurrogateControlComparison,
    SurrogateStepModel,
    compare_surrogate_control,
    fit_surrogate_step_model,
    surrogate_receding_horizon_control,
    surrogate_step,
)
from .swarmalators import (
    SwarmalatorOrderParameters,
    SwarmalatorTrajectory,
    integrate_swarmalators,
    swarmalator_field,
    swarmalator_order_parameters,
)
from .synchronisation_certificate import (
    SynchronisationCertificate,
    certify_synchronisation,
    contraction_rate,
    phase_cohesiveness,
    potential_decrease_rate,
    synchronisation_potential,
)
from .topological_synchronisation import (
    HodgeComponents,
    HodgeStructure,
    TopologicalKuramotoTrajectory,
    hodge_decomposition,
    integrate_topological_kuramoto,
    simplicial_hodge_structure,
    topological_kuramoto_field,
    topological_order_parameter,
)
from .triadic_mean_field import (
    last_triadic_mean_field_force_tier_used,
    last_triadic_mean_field_jacobian_tier_used,
    triadic_mean_field_force,
    triadic_mean_field_jacobian,
)
from .winfree import (
    WinfreeTrajectory,
    integrate_winfree,
    winfree_field,
    winfree_jacobian,
)

__all__ = [
    "MultiLangDispatcher",
    "available_tiers",
    "daido_mean_field_force",
    "daido_mean_field_jacobian",
    "last_daido_mean_field_force_tier_used",
    "last_daido_mean_field_jacobian_tier_used",
    "daido_mode_phase",
    "daido_mode_phase_gradient",
    "daido_mode_phase_hessian",
    "last_daido_mode_phase_gradient_tier_used",
    "last_daido_mode_phase_hessian_tier_used",
    "last_daido_mode_phase_tier_used",
    "daido_order_parameter",
    "daido_order_parameter_gradient",
    "daido_order_parameter_hessian",
    "dispatch",
    "jax_kuramoto_delayed_ensemble",
    "jax_kuramoto_delayed_ensemble_gradient",
    "jax_kuramoto_delayed_gradient",
    "jax_kuramoto_delayed_trajectory",
    "jax_kuramoto_dopri_trajectory",
    "jax_kuramoto_euler_trajectory",
    "jax_kuramoto_rk4_ensemble",
    "jax_kuramoto_rk4_ensemble_gradient",
    "jax_kuramoto_rk4_gradient",
    "jax_kuramoto_rk4_trajectory",
    "jax_networked_inertial_trajectory",
    "jax_networked_noisy_trajectory",
    "jax_networked_symplectic_inertial_trajectory",
    "MpcControlGradients",
    "MpcOptimumSensitivity",
    "RecedingHorizonResult",
    "jax_mpc_control_value_and_grad",
    "jax_mpc_horizon_control",
    "jax_mpc_optimum",
    "mpc_optimum_parameter_sensitivity",
    "mpc_plan_energy_gradient",
    "receding_horizon_control",
    "SurrogateStepModel",
    "SurrogateControlComparison",
    "fit_surrogate_step_model",
    "surrogate_step",
    "surrogate_receding_horizon_control",
    "compare_surrogate_control",
    "TerminalObjective",
    "coherence_objective",
    "interaction_energy_objective",
    "phase_target_objective",
    "synchronisation_value_and_grad",
    "terminal_objective_value",
    "terminal_objective_value_and_grad",
    "CouplingDesignResult",
    "CouplingProjection",
    "design_synchronising_coupling",
    "optimise_coupling",
    "symmetric_nonnegative_projection",
    "PinningDesignResult",
    "design_pinning",
    "pinning_coherence_value",
    "pinning_coherence_value_and_grad",
    "SystemIdentificationResult",
    "learn_coupling",
    "trajectory_match_value",
    "trajectory_match_value_and_grad",
    "phase_raster",
    "order_parameter_timeseries",
    "chimera_snapshot",
    "network_phase_embedding",
    "StabilitySpectrum",
    "is_synchronisation_stable",
    "stability_spectrum",
    "synchronisation_rate",
    "SaddleNodePoint",
    "fold_defining_jacobian",
    "fold_defining_residual",
    "locate_saddle_node",
    "critical_coupling",
    "gaussian_critical_coupling",
    "gaussian_density",
    "lorentzian_critical_coupling",
    "lorentzian_density",
    "lorentzian_order_parameter",
    "synchronised_order_parameter",
    "ott_antonsen_field",
    "ott_antonsen_order_parameter",
    "ott_antonsen_steady_state",
    "ott_antonsen_terminal_order_parameter_value_and_grad",
    "ott_antonsen_trajectory",
    "lyapunov_spectrum",
    "maximal_lyapunov_exponent",
    "ContinuationBranch",
    "HysteresisLoop",
    "MeanFieldForce",
    "continuation_sweep",
    "hysteresis_loop",
    "triadic_hysteresis_loop",
    "InertialTrajectory",
    "PhaseForce",
    "PhaseJacobian",
    "PhasePotential",
    "inertial_energy",
    "inertial_jacobian",
    "inertial_vector_field",
    "integrate_inertial",
    "InertialGradients",
    "inertial_state_sensitivity",
    "inertial_terminal_value_and_grad",
    "AdaptiveGradients",
    "adaptive_state_sensitivity",
    "adaptive_terminal_value_and_grad",
    "NoisyGradients",
    "noisy_phase_sensitivity",
    "noisy_terminal_value_and_grad",
    "DelayedGradients",
    "delayed_delay_gradient",
    "delayed_delay_sensitivity",
    "delayed_phase_sensitivity",
    "delayed_terminal_value_and_grad",
    "QifMeanFieldGradients",
    "QifMeanFieldTrajectory",
    "integrate_qif_mean_field",
    "kuramoto_order_parameter_from_macro",
    "macro_from_kuramoto_order_parameter",
    "qif_mean_field_fixed_point",
    "qif_mean_field_jacobian",
    "qif_mean_field_rates",
    "qif_mean_field_terminal_value_and_grad",
    "qif_potential_from_theta",
    "theta_from_qif_potential",
    "WatanabeStrogatzTrajectory",
    "integrate_watanabe_strogatz",
    "watanabe_strogatz_constants",
    "watanabe_strogatz_invariant",
    "watanabe_strogatz_order_parameter",
    "watanabe_strogatz_phases",
    "CoordinatedResetGradients",
    "CoordinatedResetTrajectory",
    "coordinated_reset_phases",
    "coordinated_reset_sites",
    "coordinated_reset_terminal_value_and_grad",
    "integrate_coordinated_reset",
    "BasinStabilityEstimate",
    "synchronisation_basin_stability",
    "integrate_symplectic_inertial",
    "KuramotoParameters",
    "KuramotoSystem",
    "KuramotoIvpSolution",
    "kuramoto_ode_rhs",
    "kuramoto_ode_jacobian",
    "solve_kuramoto_ivp",
    "mean_field_phase_rule",
    "mean_field_phase_rule_jacobian",
    "networked_phase_rule",
    "networked_phase_rule_jacobian",
    "KuramotoParameterGrid",
    "Observable",
    "ParameterSweepResult",
    "sweep_parameter_grid",
    "mean_order_parameter",
    "terminal_order_parameter",
    "metastability",
    "frequency_spread",
    "PseudoArclengthBranch",
    "pseudo_arclength_continuation",
    "CollectiveControlGradients",
    "ForcedCollectiveTrajectory",
    "collective_control_value_and_grad",
    "integrate_forced_collective",
    "optimise_collective_forcing",
    "ControlledNetworkTrajectory",
    "NetworkControlGradients",
    "integrate_controlled_network",
    "network_control_value_and_grad",
    "optimise_network_control",
    "CouplingFunctionEstimate",
    "CouplingFunctionGradients",
    "coupling_function_value",
    "infer_coupling_function",
    "coupling_function_trajectory_value_and_grad",
    "refine_coupling_function",
    "DynamicalBayesianPosterior",
    "TimeVaryingCouplingHistory",
    "infer_network_bayesian",
    "track_time_varying_coupling",
    "kuramoto_sdre_gain",
    "sdre_control_input",
    "integrate_sdre_controlled_kuramoto",
    "DesynchronisingPolicy",
    "PolicyRolloutGradients",
    "policy_rollout_value_and_grad",
    "learn_desynchronising_policy",
    "OscillatorIsingTrajectory",
    "oscillator_ising_field",
    "oscillator_ising_energy",
    "ising_spins",
    "ising_hamiltonian",
    "cut_value",
    "integrate_oscillator_ising_machine",
    "QuantumVanDerPolTrajectory",
    "vacuum_state",
    "integrate_quantum_vanderpol",
    "coherent_amplitude",
    "mean_photon_number",
    "phase_distribution",
    "phase_synchronisation",
    "HodgeStructure",
    "HodgeComponents",
    "TopologicalKuramotoTrajectory",
    "simplicial_hodge_structure",
    "hodge_decomposition",
    "topological_kuramoto_field",
    "integrate_topological_kuramoto",
    "topological_order_parameter",
    "SynchronisationCertificate",
    "phase_cohesiveness",
    "contraction_rate",
    "synchronisation_potential",
    "potential_decrease_rate",
    "certify_synchronisation",
    "NeuralLyapunovCertificate",
    "LyapunovCertificateReport",
    "LyapunovCounterexample",
    "fit_neural_lyapunov_certificate",
    "certify_neural_lyapunov",
    "falsify_neural_lyapunov",
    "neural_lyapunov_value",
    "neural_lyapunov_decrease",
    "FormalLyapunovCertificate",
    "LyapunovLipschitzBounds",
    "neural_lyapunov_lipschitz_bounds",
    "formally_certify_neural_lyapunov",
    "PermutationSignificanceResult",
    "permutation_significance_test",
    "SparseDynamicsModel",
    "discover_phase_dynamics",
    "SparseDynamicsEstimator",
    "CouplingFunctionEstimator",
    "StuartLandauTrajectory",
    "stuart_landau_field",
    "stuart_landau_jacobian",
    "integrate_stuart_landau",
    "amplitudes",
    "stuart_landau_order_parameter",
    "is_oscillation_death",
    "SwarmalatorTrajectory",
    "SwarmalatorOrderParameters",
    "swarmalator_field",
    "integrate_swarmalators",
    "swarmalator_order_parameters",
    "WinfreeTrajectory",
    "winfree_field",
    "winfree_jacobian",
    "integrate_winfree",
    "MultiplexTrajectory",
    "multiplex_field",
    "multiplex_jacobian",
    "integrate_multiplex",
    "layer_order_parameters",
    "interlayer_synchronisation",
    "MultiplexSynchronisationStability",
    "master_stability_function",
    "multiplex_synchronisation_stability",
    "HigherOrderWatanabeStrogatzTrajectory",
    "integrate_higher_order_watanabe_strogatz",
    "BasinEstimate",
    "estimate_ring_basins",
    "is_twisted_state_stable",
    "ring_coupling_matrix",
    "twisted_state",
    "twisted_state_eigenvalues",
    "winding_number",
    "DopriTrajectory",
    "jax_kuramoto_dopri_trajectory",
    "jax_kuramoto_euler_trajectory",
    "kuramoto_dopri_trajectory",
    "kuramoto_dopri_vjp",
    "last_kuramoto_dopri_trajectory_tier_used",
    "kuramoto_euler_trajectory",
    "kuramoto_euler_vjp",
    "kuramoto_rk4_trajectory",
    "kuramoto_rk4_vjp",
    "last_kuramoto_rk4_trajectory_tier_used",
    "last_kuramoto_rk4_vjp_tier_used",
    "last_kuramoto_euler_trajectory_tier_used",
    "last_kuramoto_euler_vjp_tier_used",
    "kuramoto_interaction_energy",
    "kuramoto_interaction_energy_gradient",
    "kuramoto_interaction_energy_hessian",
    "last_kuramoto_interaction_energy_gradient_tier_used",
    "last_kuramoto_interaction_energy_hessian_tier_used",
    "last_kuramoto_interaction_energy_tier_used",
    "last_daido_gradient_tier_used",
    "last_daido_hessian_tier_used",
    "last_daido_tier_used",
    "last_gradient_tier_used",
    "last_hessian_tier_used",
    "last_local_order_parameter_jacobian_tier_used",
    "last_local_order_parameter_tier_used",
    "local_mean_phase",
    "local_mean_phase_jacobian",
    "last_local_mean_phase_tier_used",
    "last_local_mean_phase_jacobian_tier_used",
    "local_order_parameter",
    "local_order_parameter_jacobian",
    "last_mean_field_force_tier_used",
    "last_mean_field_jacobian_tier_used",
    "last_mean_phase_gradient_tier_used",
    "last_mean_phase_hessian_tier_used",
    "last_mean_phase_tier_used",
    "last_tier_used",
    "mean_field_force",
    "mean_field_jacobian",
    "NoisyKuramotoRun",
    "StochasticForce",
    "integrate_noisy_kuramoto",
    "noisy_kuramoto_step",
    "FrequencyDensity",
    "lorentzian_noisy_critical_coupling",
    "noisy_critical_coupling",
    "noisy_stationary_order_parameter",
    "DelayedForce",
    "DelayedTrajectory",
    "delayed_mean_field_force",
    "delayed_networked_force",
    "integrate_delayed_kuramoto",
    "is_synchronised_branch_stable",
    "stable_synchronised_frequencies",
    "synchronised_branch_stability",
    "synchronised_frequency_residual",
    "synchronised_frequency_roots",
    "AdaptivePhaseForce",
    "AdaptiveTrajectory",
    "PlasticityRule",
    "adaptive_vector_field",
    "hebbian_adaptive_jacobian",
    "hebbian_coupling_equilibrium",
    "hebbian_plasticity_rate",
    "integrate_adaptive_kuramoto",
    "simplex_mean_field_force",
    "simplex_mean_field_jacobian",
    "hyperedge_force",
    "hyperedge_jacobian",
    "CouplingTerm",
    "heterogeneous_force",
    "heterogeneous_force_components",
    "heterogeneous_jacobian",
    "hyperedge_term",
    "pairwise_term",
    "simplex_mean_field_term",
    "FrequencyOrder",
    "effective_frequencies",
    "frequency_locked_fraction",
    "frequency_order_diagnostics",
    "frequency_synchronisation_index",
    "frequency_synchronisation_index_gradient",
    "ChimeraDiagnostics",
    "chimera_diagnostics",
    "chimera_index",
    "chimera_index_gradient",
    "community_metastability",
    "community_order_parameters",
    "metastability_index",
    "metastability_index_gradient",
    "mutual_information_matrix",
    "normalised_phase_entropy",
    "pairwise_mutual_information",
    "phase_entropy",
    "phase_entropy_series",
    "coherence_matrix",
    "coherence_spectrum",
    "leading_coherence_eigenvector",
    "mean_coherence_matrix",
    "phase_locking_matrix",
    "ClusterPartition",
    "cluster_count",
    "cluster_partition",
    "phase_clusters",
    "mean_phase",
    "mean_phase_gradient",
    "mean_phase_hessian",
    "networked_kuramoto_force",
    "networked_kuramoto_jacobian",
    "SparseKuramotoCoupling",
    "ring_sparse_coupling",
    "sparse_coupling_from_scipy",
    "sparse_coupling_from_edges",
    "SparseStorageReport",
    "SparseExecutionReport",
    "sparse_kuramoto_execution_report",
    # Public additions after the frozen export order: delayed second order, replicated noisy
    # expectations, identifiability and held-out evaluation of network inference, and
    # network control under held-out disturbances.
    "jax_kuramoto_delayed_hessian_vector_product",
    "EXPECTATION_ESTIMAND",
    "NoisyExpectationEstimate",
    "noisy_expectation_value_and_grad",
    "IDENTIFIABILITY_PRIOR_RATIO",
    "NOISE_FREE_RATIO",
    "HeldOutEvaluation",
    "InverseProblemSplit",
    "evaluate_held_out",
    "fit_with_held_out",
    "ControlDisturbance",
    "ControlRobustnessReport",
    "DisturbedControlOutcome",
    "evaluate_control_under_disturbances",
    "DecayingKuramotoCoupling",
    "RecordedKuramotoRun",
    "decaying_kuramoto_force",
    "decaying_kuramoto_rk4",
    "decaying_kuramoto_dopri",
    "sparse_networked_kuramoto_force",
    "sparse_kuramoto_euler_trajectory",
    "sparse_kuramoto_rk4_trajectory",
    "last_networked_kuramoto_force_tier_used",
    "last_networked_kuramoto_jacobian_tier_used",
    "GraphLike",
    "coupling_from_networkx",
    "graph_from_networked_coupling",
    "networked_delayed_trajectory",
    "last_networked_delayed_trajectory_tier_used",
    "jax_networked_inertial_trajectory",
    "networked_inertial_trajectory",
    "last_networked_inertial_trajectory_tier_used",
    "jax_networked_noisy_trajectory",
    "networked_noisy_trajectory",
    "last_networked_noisy_trajectory_tier_used",
    "jax_networked_symplectic_inertial_trajectory",
    "networked_symplectic_inertial_trajectory",
    "last_networked_symplectic_inertial_trajectory_tier_used",
    "order_parameter",
    "order_parameter_gradient",
    "order_parameter_hessian",
    "sakaguchi_mean_field_force",
    "sakaguchi_mean_field_jacobian",
    "triadic_mean_field_force",
    "triadic_mean_field_jacobian",
    "last_triadic_mean_field_force_tier_used",
    "last_triadic_mean_field_jacobian_tier_used",
    "last_sakaguchi_mean_field_force_tier_used",
    "last_sakaguchi_mean_field_jacobian_tier_used",
    "sakaguchi_force",
    "sakaguchi_jacobian",
    "last_sakaguchi_force_tier_used",
    "last_sakaguchi_jacobian_tier_used",
]

import math
import sys
from typing import Final

import numpy as np
from numpy.typing import NDArray

RANDOM_STATE_BYTES_PER_AMPLITUDE: Final[int] = 48
"""Peak bytes held per amplitude while a random state is being built.

The returned vector is complex128, sixteen bytes per amplitude, but building it
also holds two float64 draws and one complex temporary at the same time, so the
peak is three times the size of the result. Admission is checked against the
peak rather than the result, because the peak is what has to fit.
"""

DEFAULT_RANDOM_STATE_MAX_GIB: Final[float] = 1.0
"""Default admission budget for one random state, in GiB.

This package deliberately does not reach for the ``scpn_quantum_control``
dense-budget owner: that package depends on this one, and importing it here
would invert the dependency. The budget is therefore local, explicit and
overridable per call.
"""

_GIB: Final[int] = 1024**3


def rust_random_state(
    n_qubits: int,
    seed: int = 42,
    *,
    max_gib: float = DEFAULT_RANDOM_STATE_MAX_GIB,
) -> NDArray[np.complex128]:
    """Return a normalised complex random state vector for fallback tests.

    The draws come from a generator local to this call. The previous
    implementation called :func:`numpy.random.seed`, which reseeds and then
    consumes the caller's global generator, so ``rust_random_state(1, 42)``
    silently replaced an unrelated stream the caller had seeded itself.

    The generator is a legacy :class:`numpy.random.RandomState` rather than a
    modern :class:`numpy.random.Generator`, and that is a deliberate
    compatibility choice. ``RandomState(seed).randn(...)`` reproduces exactly
    the bytes the global ``numpy.random.seed(seed)`` path produced, so every
    state this function has ever returned for a given seed is unchanged. A
    modern generator would have produced different values for every seed, which
    would silently invalidate any comparison against an earlier run.

    Parameters
    ----------
    n_qubits
        Non-negative qubit count. The returned vector has ``2**n_qubits``
        amplitudes.
    seed
        Integer seed in ``[0, 2**32)`` for the local generator. The same seed gives
        the same vector, and different seeds give different vectors.
    max_gib
        Positive finite real budget in GiB, with a finite byte conversion.
        Booleans are rejected. This admits declared dense buffers, not total
        process memory or allocator overhead. See
        :data:`RANDOM_STATE_BYTES_PER_AMPLITUDE`.

    Returns
    -------
    numpy.ndarray
        Complex128 vector of shape ``(2**n_qubits,)`` with unit Euclidean norm.

    Raises
    ------
    ValueError
        If ``n_qubits`` or ``seed`` is not a non-negative integer, if
        ``max_gib`` is not positive and finite, or if the draw degenerates to a
        zero vector that cannot be normalised.
    MemoryError
        If the declared peak exceeds ``max_gib`` or native addressability.

    """
    if isinstance(n_qubits, bool) or not isinstance(n_qubits, int) or n_qubits < 0:
        raise ValueError(f"n_qubits must be a non-negative integer, got {n_qubits!r}")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
    if seed >= 2**32:
        raise ValueError("seed must be smaller than 2**32")
    if isinstance(max_gib, (bool, np.bool_)) or not isinstance(
        max_gib, (int, float, np.integer, np.floating)
    ):
        raise ValueError("max_gib must be positive and finite")
    try:
        budget = float(max_gib)
        budget_as_bytes = budget * _GIB
    except (OverflowError, ValueError) as exc:
        raise ValueError("max_gib must be positive and finite") from exc
    if not (math.isfinite(budget_as_bytes) and budget > 0.0):
        raise ValueError("max_gib must be positive and finite")

    if (
        n_qubits >= sys.maxsize.bit_length()
        or (sys.maxsize >> n_qubits) < RANDOM_STATE_BYTES_PER_AMPLITUDE
    ):
        raise MemoryError("random state exceeds native addressability")

    dimension = 2**n_qubits
    peak_bytes = dimension * RANDOM_STATE_BYTES_PER_AMPLITUDE
    budget_bytes = int(budget_as_bytes)
    if peak_bytes > budget_bytes:
        raise MemoryError(
            f"random state for n_qubits={n_qubits} needs about "
            f"{peak_bytes / _GIB:.2f} GiB at peak, above the {max_gib:.2f} GiB budget"
        )

    generator = np.random.RandomState(seed)
    state = generator.randn(dimension) + 1j * generator.randn(dimension)
    norm = float(np.linalg.norm(state))
    if not (math.isfinite(norm) and norm > 0.0):
        raise ValueError(f"random draw could not be normalised, norm was {norm!r}")
    return np.asarray(state / norm, dtype=np.complex128)
