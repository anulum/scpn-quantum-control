# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Training
"""Parameter-shift gradient training for QuantumDenseLayer.

Differentiate the unprojected CRy MSE objective; project only training iterates.
One CRy expectation has frequencies 1/2 and 1; squaring its residual adds
3/2 and 2. Shift probes evaluate this spectrum without weight clipping.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Final, Literal

import numpy as np
from numpy.typing import NDArray
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from ..dense_budget import require_dense_allocation
from ..differentiable import (
    DifferentiableOptimizer,
    GradientResult,
    Parameter,
    ParameterBounds,
    multi_frequency_parameter_shift_rule,
    value_and_parameter_shift_grad,
)
from ..phase.gradient_descent import (
    ParameterShiftTrainingCertificate,
    ParameterShiftTrainingResult,
    parameter_shift_gradient_descent,
    validate_parameter_shift_training,
)
from .qlayer import QuantumDenseLayer
from .qsynapse import QuantumSynapse

_MSE_SHIFT_RULE = multi_frequency_parameter_shift_rule((0.5, 1.0, 1.5, 2.0))


@dataclass(frozen=True)
class QSNNTrainingDiagnostics:
    """Machine-checkable convergence evidence for QSNN parameter-shift training."""

    initial_loss: float
    final_loss: float
    best_loss: float
    loss_decrease: float
    max_loss_increase: float
    monotone_loss: bool
    best_improved: bool

    def to_dict(self) -> dict[str, object]:
        """Return JSON-serialisable training diagnostics."""
        return {
            "initial_loss": self.initial_loss,
            "final_loss": self.final_loss,
            "best_loss": self.best_loss,
            "loss_decrease": self.loss_decrease,
            "max_loss_increase": self.max_loss_increase,
            "monotone_loss": self.monotone_loss,
            "best_improved": self.best_improved,
        }


@dataclass(frozen=True)
class QSNNTrainingRun:
    """Structured QSNN training result with parameter-shift evaluation accounting."""

    loss_history: tuple[float, ...]
    diagnostics: QSNNTrainingDiagnostics
    epochs: int
    n_samples: int
    learning_rate: float
    parameter_shift_evaluations: int

    def to_dict(self) -> dict[str, object]:
        """Return JSON-serialisable training evidence."""
        return {
            "loss_history": list(self.loss_history),
            "diagnostics": self.diagnostics.to_dict(),
            "epochs": self.epochs,
            "n_samples": self.n_samples,
            "learning_rate": self.learning_rate,
            "parameter_shift_evaluations": self.parameter_shift_evaluations,
        }


@dataclass(frozen=True)
class QSNNParameterShiftDescentRun:
    """Full-batch QSNN descent result backed by phase parameter-shift training."""

    training: ParameterShiftTrainingResult
    certificate: ParameterShiftTrainingCertificate
    n_samples: int
    n_parameters: int
    backend: str

    @property
    def loss_history(self) -> tuple[float, ...]:
        """Optimiser objective values recorded as QSNN loss history."""
        return self.training.value_history

    @property
    def best_loss(self) -> float:
        """Lowest full-batch QSNN loss observed during descent."""
        return self.training.best_value

    def to_dict(self) -> dict[str, object]:
        """Return JSON-serialisable full-batch training evidence."""
        return {
            "training": self.training.to_dict(),
            "certificate": self.certificate.to_dict(),
            "n_samples": self.n_samples,
            "n_parameters": self.n_parameters,
            "backend": self.backend,
            "loss_history": list(self.loss_history),
            "best_loss": self.best_loss,
        }


def _validated_loss_history(loss_history: tuple[float, ...]) -> NDArray[np.float64]:
    """Validate recorded epoch losses and return their float64 vector.

    Parameters
    ----------
    loss_history
        Recorded mean squared losses, in epoch order.

    Returns
    -------
    NDArray[np.float64]
        Nonempty, finite, nonnegative, one-dimensional loss history.

    Raises
    ------
    ValueError
        If the history is empty, non-flat, non-finite or negative.

    """
    if not loss_history:
        raise ValueError("loss_history must contain at least one epoch")
    losses = np.asarray(loss_history, dtype=np.float64)
    if losses.shape != (len(loss_history),):
        raise ValueError("loss_history must be a flat vector")
    if not np.all(np.isfinite(losses)):
        raise ValueError("loss_history must contain only finite losses")
    if np.any(losses < 0):
        raise ValueError("loss_history must contain nonnegative losses")
    return losses


def _validated_synapse_vector(
    values: NDArray[np.float64],
    expected: int,
    *,
    name: str,
    value_kind: Literal["values", "angles"] = "values",
) -> NDArray[np.float64]:
    """Validate flat finite synapse parameters while retaining their numeric units.

    Parameters
    ----------
    values
        Synapse weights or CRy angles, in the caller's units.
    expected
        Required number of synapse parameters.
    name
        Vector description used in validation errors.
    value_kind
        Plural description of the elements used in finiteness errors.

    Returns
    -------
    NDArray[np.float64]
        Float64 vector of shape ``(expected,)`` with its original numeric values.

    Raises
    ------
    ValueError
        If the vector shape differs or a value is non-finite.

    """
    vector = np.asarray(values, dtype=np.float64)
    if vector.shape != (expected,):
        raise ValueError(f"{name} must have shape ({expected},)")
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain only finite {value_kind}")
    return vector


def _training_diagnostics(loss_history: tuple[float, ...]) -> QSNNTrainingDiagnostics:
    """Summarise convergence from recorded nonnegative epoch losses.

    Parameters
    ----------
    loss_history
        Mean squared losses in epoch order.

    Returns
    -------
    QSNNTrainingDiagnostics
        Initial, final and best losses, loss decrease and monotonicity checks.

    Raises
    ------
    ValueError
        If the history is empty, non-flat, non-finite or negative.

    """
    losses = _validated_loss_history(loss_history)
    deltas = np.diff(losses)
    max_increase = float(np.max(deltas)) if deltas.size else 0.0
    max_increase = max(0.0, max_increase)
    initial = float(losses[0])
    final = float(losses[-1])
    best = float(np.min(losses))
    return QSNNTrainingDiagnostics(
        initial_loss=initial,
        final_loss=final,
        best_loss=best,
        loss_decrease=initial - best,
        max_loss_increase=max_increase,
        monotone_loss=bool(max_increase <= 1e-12),
        best_improved=bool(best <= initial + 1e-12),
    )


QSNN_CHECKPOINT_SCHEMA: Final[str] = "qsnn_training_checkpoint.v2"
QSNN_RANDOMNESS: Final[str] = (
    "none consumed: forward passes are exact statevectors and parameter-shift gradients are "
    "deterministic; the trainer reads and writes no global or local random state"
)
QSNN_EVALUATION_CLAIM_BOUNDARY: Final[str] = (
    "held-out loss on the given in-distribution samples only; out-of-distribution samples are "
    "flagged, not scored; no physical fidelity, domain generalisation or advantage claim"
)


_CHECKPOINT_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "schema",
        "weights",
        "learning_rate",
        "completed_epochs",
        "loss_history",
        "n_neurons",
        "n_inputs",
        "training_row_digests",
        "feature_low",
        "feature_high",
        "randomness",
    }
)


def _row_digest(row: NDArray[np.float64]) -> str:
    """Return the SHA-256 identity of one sample as the circuit encodes it.

    The encoder applies ``ry(pi * clip(x, 0, 1))`` to every feature, so two rows
    that agree after clipping, including both signed zeros, drive the identical
    circuit. They share one identity, which makes the train/test overlap check
    refuse every held-out sample the model cannot tell apart from a training one.
    The identity binds the row shape and the little-endian float64 bytes of the
    clipped values; it does not merge rows that differ after clipping.
    """
    encoded = np.clip(np.asarray(row, dtype=np.float64), 0.0, 1.0)
    encoded = np.where(encoded == 0.0, 0.0, encoded)
    digest = hashlib.sha256()
    digest.update(str(encoded.shape).encode("ascii"))
    digest.update(np.ascontiguousarray(encoded, dtype="<f8").tobytes())
    return digest.hexdigest()


def _checkpoint_floats(payload: dict[str, object], name: str) -> tuple[float, ...] | None:
    """Decode one optional list of ``float.hex`` strings from checkpoint JSON."""
    values = payload[name]
    if values is None:
        return None
    if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
        raise ValueError(f"QSNN checkpoint {name} must be a list of float.hex strings or null")
    return tuple(float.fromhex(value) for value in values)


def _checkpoint_integer(payload: dict[str, object], name: str) -> int:
    """Decode one JSON integer from checkpoint JSON, refusing booleans and floats."""
    value = payload[name]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"QSNN checkpoint {name} must be a JSON integer")
    return value


@dataclass(frozen=True)
class QSNNTrainingCheckpoint:
    """Everything needed to resume training exactly.

    The optimiser is plain gradient descent, so its whole state is the learning rate;
    ``randomness`` states that no random state exists to save. Training-row digests and the
    training feature box travel with the checkpoint so that a resumed trainer still refuses
    overlapping test data and flags out-of-distribution samples. Schema ``v2`` digests each
    row as the circuit encodes it (clipped to ``[0, 1]``, signed zeros merged); ``v1``
    digested raw feature bytes and is refused, because its digests cannot be converted.
    """

    weights: tuple[float, ...]
    learning_rate: float
    completed_epochs: int
    loss_history: tuple[float, ...]
    n_neurons: int
    n_inputs: int
    training_row_digests: tuple[str, ...]
    feature_low: tuple[float, ...] | None
    feature_high: tuple[float, ...] | None
    randomness: str = QSNN_RANDOMNESS
    schema: str = QSNN_CHECKPOINT_SCHEMA

    def to_json(self) -> str:
        """Serialise exactly; floats are written as ``float.hex``.

        Returns
        -------
        str
            JSON text of the checkpoint.

        """

        def hexes(values: tuple[float, ...] | None) -> list[str] | None:
            return None if values is None else [float(value).hex() for value in values]

        return json.dumps(
            {
                "schema": self.schema,
                "weights": hexes(self.weights),
                "learning_rate": float(self.learning_rate).hex(),
                "completed_epochs": self.completed_epochs,
                "loss_history": hexes(self.loss_history),
                "n_neurons": self.n_neurons,
                "n_inputs": self.n_inputs,
                "training_row_digests": list(self.training_row_digests),
                "feature_low": hexes(self.feature_low),
                "feature_high": hexes(self.feature_high),
                "randomness": self.randomness,
            },
            sort_keys=True,
            allow_nan=False,
        )

    @classmethod
    def from_json(cls, text: str) -> QSNNTrainingCheckpoint:
        """Parse a checkpoint, refusing another schema or randomness statement.

        Parameters
        ----------
        text
            Output of :meth:`to_json`.

        Returns
        -------
        QSNNTrainingCheckpoint
            The parsed checkpoint.

        Raises
        ------
        ValueError
            If the text is not a JSON object with exactly the checkpoint fields, the
            schema or randomness statement differs, or any field has the wrong JSON
            type: integers must be JSON integers, floats ``float.hex`` strings and
            row digests strings.

        """
        payload = json.loads(text)
        if not isinstance(payload, dict) or set(payload) != _CHECKPOINT_FIELDS:
            raise ValueError("QSNN checkpoint must be a JSON object with exactly its fields")
        if payload["schema"] != QSNN_CHECKPOINT_SCHEMA:
            raise ValueError("unsupported QSNN checkpoint schema")
        if payload["randomness"] != QSNN_RANDOMNESS:
            raise ValueError("QSNN checkpoint randomness statement differs from this trainer")
        weights = _checkpoint_floats(payload, "weights")
        history = _checkpoint_floats(payload, "loss_history")
        if weights is None or history is None:
            raise ValueError("QSNN checkpoint must carry weights and a loss history")
        learning_rate = payload["learning_rate"]
        if not isinstance(learning_rate, str):
            raise ValueError("QSNN checkpoint learning_rate must be a float.hex string")
        digests = payload["training_row_digests"]
        if not isinstance(digests, list) or not all(isinstance(item, str) for item in digests):
            raise ValueError("QSNN checkpoint training_row_digests must be a list of strings")
        return cls(
            weights=weights,
            learning_rate=float.fromhex(learning_rate),
            completed_epochs=_checkpoint_integer(payload, "completed_epochs"),
            loss_history=history,
            n_neurons=_checkpoint_integer(payload, "n_neurons"),
            n_inputs=_checkpoint_integer(payload, "n_inputs"),
            training_row_digests=tuple(digests),
            feature_low=_checkpoint_floats(payload, "feature_low"),
            feature_high=_checkpoint_floats(payload, "feature_high"),
        )


@dataclass(frozen=True)
class QSNNEvaluation:
    """Held-out evaluation with out-of-distribution samples flagged.

    Attributes
    ----------
    n_samples
        Number of evaluated samples.
    out_of_distribution
        Per sample, whether any feature lies outside the training feature box.
    out_of_distribution_count
        Number of flagged samples.
    in_distribution_loss
        Mean squared error over the unflagged samples, or ``None`` when every sample is flagged.
    claim_boundary
        What the numbers may be cited for.

    """

    n_samples: int
    out_of_distribution: tuple[bool, ...]
    out_of_distribution_count: int
    in_distribution_loss: float | None
    claim_boundary: str = QSNN_EVALUATION_CLAIM_BOUNDARY


class QSNNTrainer:
    """Gradient-based trainer for QuantumDenseLayer via parameter-shift rule."""

    def __init__(
        self,
        layer: QuantumDenseLayer,
        lr: float = 0.01,
        *,
        max_dense_gib: float | None = None,
    ) -> None:
        """Bind a layer to the parameter-shift trainer.

        Every forward pass simulates the layer densely, so the qubit count fixes
        a ``2**n_qubits`` statevector. Admission is checked at construction and
        again before each forward-pass circuit is built, since the layer and
        active process budget may change. The saved explicit budget, when given,
        applies to later passes too. Two complex-vector equivalents account for
        the state and the real absolute-value/square probability buffers.

        Parameters
        ----------
        layer
            Quantum dense layer to train.
        lr
            Learning rate for the descent optimiser.
        max_dense_gib
            Optional dense-allocation budget in GiB. ``None`` uses the active
            process budget.

        Raises
        ------
        DenseAllocationError
            If a forward-pass statevector for the layer exceeds the budget.

        """
        self.layer = layer
        self._max_dense_gib = max_dense_gib
        self._admit_forward()
        self.lr = lr
        self.optimizer = DifferentiableOptimizer(learning_rate=lr)
        self._completed_epochs = 0
        self._loss_history: list[float] = []
        self._training_rows: set[str] = set()
        self._feature_low: NDArray[np.float64] | None = None
        self._feature_high: NDArray[np.float64] | None = None

    def _record_training_data(self, X: NDArray[np.float64]) -> None:
        """Remember which samples and which feature range training has seen."""
        self._training_rows.update(_row_digest(row) for row in X)
        low, high = X.min(axis=0), X.max(axis=0)
        if self._feature_low is None or self._feature_high is None:
            self._feature_low, self._feature_high = low.copy(), high.copy()
        else:
            self._feature_low = np.minimum(self._feature_low, low)
            self._feature_high = np.maximum(self._feature_high, high)

    def checkpoint(self) -> QSNNTrainingCheckpoint:
        """Return the exact training state, including the optimiser and data custody.

        Returns
        -------
        QSNNTrainingCheckpoint
            Synapse weights, learning rate, epochs, loss history and training-data custody.

        """
        return QSNNTrainingCheckpoint(
            weights=tuple(
                float(self.layer.synapses[ni][ii].weight)
                for ni in range(self.layer.n_neurons)
                for ii in range(self.layer.n_inputs)
            ),
            learning_rate=float(self.lr),
            completed_epochs=self._completed_epochs,
            loss_history=tuple(self._loss_history),
            n_neurons=self.layer.n_neurons,
            n_inputs=self.layer.n_inputs,
            training_row_digests=tuple(sorted(self._training_rows)),
            feature_low=None if self._feature_low is None else tuple(self._feature_low.tolist()),
            feature_high=None
            if self._feature_high is None
            else tuple(self._feature_high.tolist()),
        )

    def restore(self, checkpoint: QSNNTrainingCheckpoint) -> None:
        """Resume from a checkpoint so that further training matches an uninterrupted run.

        Identity, layer dimensions, weight bounds, epoch history, data custody
        and the optimiser are checked before any synapse or trainer state is
        changed. Refusing a malformed checkpoint preserves the previous state.

        Parameters
        ----------
        checkpoint
            A checkpoint of a trainer with the same layer shape.

        Raises
        ------
        ValueError
            If the checkpoint identity, layer shape, weight bounds, epoch history,
            training-data custody, feature bounds or learning rate are invalid.

        """
        if checkpoint.schema != QSNN_CHECKPOINT_SCHEMA:
            raise ValueError("unsupported QSNN checkpoint schema")
        if checkpoint.randomness != QSNN_RANDOMNESS:
            raise ValueError("QSNN checkpoint randomness statement differs from this trainer")
        if (checkpoint.n_neurons, checkpoint.n_inputs) != (
            self.layer.n_neurons,
            self.layer.n_inputs,
        ):
            raise ValueError("checkpoint layer shape differs from this trainer's layer")
        if len(checkpoint.weights) != self.layer.n_neurons * self.layer.n_inputs:
            raise ValueError("checkpoint weight count differs from this trainer's layer")
        weights = _validated_synapse_vector(
            np.asarray(checkpoint.weights, dtype=np.float64),
            self.layer.n_neurons * self.layer.n_inputs,
            name="checkpoint weights",
        )
        synapses = [
            self.layer.synapses[ni][ii]
            for ni in range(self.layer.n_neurons)
            for ii in range(self.layer.n_inputs)
        ]
        if any(
            weight < synapse.w_min or weight > synapse.w_max
            for weight, synapse in zip(weights, synapses, strict=True)
        ):
            raise ValueError("checkpoint weights outside synapse bounds")
        low = (
            None
            if checkpoint.feature_low is None
            else np.array(checkpoint.feature_low, dtype=np.float64)
        )
        high = (
            None
            if checkpoint.feature_high is None
            else np.array(checkpoint.feature_high, dtype=np.float64)
        )
        if (low is None) != (high is None):
            raise ValueError("checkpoint feature bounds must be present together")
        if low is not None and high is not None:
            if low.shape != (self.layer.n_inputs,) or high.shape != (self.layer.n_inputs,):
                raise ValueError("checkpoint feature bounds must match the input count")
            if not np.all(np.isfinite(low)) or not np.all(np.isfinite(high)) or np.any(low > high):
                raise ValueError("checkpoint feature bounds must be finite and ordered")
        optimizer = DifferentiableOptimizer(learning_rate=checkpoint.learning_rate)
        history = list(checkpoint.loss_history)
        if checkpoint.completed_epochs < 0:
            raise ValueError("checkpoint completed_epochs must be nonnegative")
        if checkpoint.completed_epochs:
            _validated_loss_history(checkpoint.loss_history)
        if len(history) != checkpoint.completed_epochs:
            raise ValueError("checkpoint loss_history length must match completed_epochs")
        training_rows = set(checkpoint.training_row_digests)
        if bool(training_rows) != (low is not None):
            raise ValueError(
                "checkpoint training rows and feature bounds must be present together"
            )
        if checkpoint.completed_epochs and not training_rows:
            raise ValueError("checkpoint completed epochs require training data custody")
        for synapse, weight in zip(synapses, weights, strict=True):
            synapse.update_weight(float(weight))
        self.lr = checkpoint.learning_rate
        self.optimizer = optimizer
        self._completed_epochs = checkpoint.completed_epochs
        self._loss_history = history
        self._training_rows = training_rows
        self._feature_low = low
        self._feature_high = high

    def evaluate(self, X: NDArray[np.float64], y: NDArray[np.float64]) -> QSNNEvaluation:
        """Score held-out data, refusing overlap with training and flagging OOD samples.

        Parameters
        ----------
        X, y
            Held-out features and targets with the layer's shapes.

        Returns
        -------
        QSNNEvaluation
            Out-of-distribution flags and the loss over in-distribution samples.

        Raises
        ------
        ValueError
            If the trainer has seen no training data, or any held-out sample encodes to
            the same circuit as a training sample (train/test overlap). Rows that agree
            after clipping to ``[0, 1]`` are the same sample to the model. The
            out-of-distribution box stays on the raw features, so a held-out value beyond
            the training range is flagged even where clipping would hide it.

        """
        X, y = self._validate_dataset(X, y)
        if self._feature_low is None or self._feature_high is None:
            raise ValueError("evaluation requires recorded training data")
        overlap = [index for index, row in enumerate(X) if _row_digest(row) in self._training_rows]
        if overlap:
            raise ValueError(
                f"train/test overlap: held-out samples {overlap} were used in training; "
                "no held-out score is issued"
            )
        flags = np.any((self._feature_low > X) | (self._feature_high < X), axis=1)
        inside = [
            float(np.mean((self._forward_probs(row) - target) ** 2))
            for row, target, flagged in zip(X, y, flags, strict=True)
            if not flagged
        ]
        return QSNNEvaluation(
            n_samples=int(X.shape[0]),
            out_of_distribution=tuple(bool(flag) for flag in flags),
            out_of_distribution_count=int(np.count_nonzero(flags)),
            in_distribution_loss=float(np.mean(inside)) if inside else None,
        )

    def _admit_forward(self) -> None:
        """Check the current layer and budget before circuit/state construction."""
        require_dense_allocation(
            self.layer.n_qubits,
            dtype=np.complex128,
            rank=1,
            object_count=2,
            max_gib=self._max_dense_gib,
            label="QSNN forward-pass statevector",
        )

    def _build_circuit(
        self,
        inputs: NDArray[np.float64],
        *,
        values: NDArray[np.float64] | None = None,
    ) -> QuantumCircuit:
        """Build the layer circuit from stored or explicitly supplied CRy angles."""
        qc = QuantumCircuit(self.layer.n_qubits)

        for i, val in enumerate(inputs):
            qc.ry(np.pi * float(np.clip(val, 0.0, 1.0)), i)

        for n in range(self.layer.n_neurons):
            nq = self.layer.n_inputs + n
            for i in range(self.layer.n_inputs):
                angle = self.layer.synapses[n][i].theta
                if values is not None:
                    angle = float(values[n * self.layer.n_inputs + i])
                qc.cry(angle, i, nq)

        for n in range(self.layer.n_neurons - 1):
            qc.cx(self.layer.n_inputs + n, self.layer.n_inputs + n + 1)

        return qc

    def _forward_probs(
        self,
        inputs: NDArray[np.float64],
        *,
        values: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        """Forward pass returning neuron P(|1>) (continuous, not thresholded)."""
        self._admit_forward()
        qc = self._build_circuit(inputs, values=values)
        sv = Statevector.from_instruction(qc)
        probs: NDArray[np.float64] = np.array(
            [
                float(sv.probabilities([self.layer.n_inputs + n])[1])
                for n in range(self.layer.n_neurons)
            ]
        )
        return probs

    def _validate_dataset(
        self, X: NDArray[np.float64], y: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return finite two-dimensional training arrays with compatible shapes."""
        features = np.asarray(X, dtype=float)
        targets = np.asarray(y, dtype=float)
        if features.ndim != 2:
            raise ValueError("X must be a two-dimensional array")
        if targets.ndim != 2:
            raise ValueError("y must be a two-dimensional array")
        if features.shape[0] == 0:
            raise ValueError("QSNN training requires at least one sample")
        if features.shape[0] != targets.shape[0]:
            raise ValueError("X and y must have the same sample count")
        if features.shape[1] != self.layer.n_inputs:
            raise ValueError(
                f"X must have {self.layer.n_inputs} input columns, got {features.shape[1]}"
            )
        if targets.shape[1] != self.layer.n_neurons:
            raise ValueError(
                f"y must have {self.layer.n_neurons} target columns, got {targets.shape[1]}"
            )
        if not np.all(np.isfinite(features)):
            raise ValueError("X must contain only finite values")
        if not np.all(np.isfinite(targets)):
            raise ValueError("y must contain only finite values")
        return features.astype(np.float64, copy=True), targets.astype(np.float64, copy=True)

    @staticmethod
    def _validate_epochs(epochs: int) -> int:
        epoch_count = int(epochs)
        if epoch_count <= 0:
            raise ValueError("epochs must be positive")
        return epoch_count

    @staticmethod
    def _set_synapse_theta(synapse: QuantumSynapse, theta: float) -> None:
        """Set a synapse through its weight API from a target CRy angle."""
        w_min = float(synapse.w_min)
        w_max = float(synapse.w_max)
        weight = theta / np.pi * (w_max - w_min) + w_min
        synapse.update_weight(weight)

    def _theta_values(self) -> NDArray[np.float64]:
        """Return current synapse CRy angles as a flat parameter vector."""
        return np.array(
            [
                self.layer.synapses[ni][ii].theta
                for ni in range(self.layer.n_neurons)
                for ii in range(self.layer.n_inputs)
            ],
            dtype=np.float64,
        )

    def _set_theta_values(self, values: NDArray[np.float64]) -> None:
        """Set synapse CRy angles through the existing bounded weight conversion.

        Parameters
        ----------
        values
            Finite CRy angles in radians, with shape ``(n_neurons * n_inputs,)``.
            The synapses retain their existing weight-clamping behaviour.

        Raises
        ------
        ValueError
            If the vector has the wrong shape or contains a non-finite angle,
            before changing any synapse.

        """
        expected = self.layer.n_neurons * self.layer.n_inputs
        angles = _validated_synapse_vector(values, expected, name="values", value_kind="angles")
        flat_index = 0
        for ni in range(self.layer.n_neurons):
            for ii in range(self.layer.n_inputs):
                self._set_synapse_theta(
                    self.layer.synapses[ni][ii],
                    float(angles[flat_index]),
                )
                flat_index += 1

    def _batch_loss(
        self, X: NDArray[np.float64], y: NDArray[np.float64], values: NDArray[np.float64]
    ) -> float:
        """Return full-batch MSE loss for a flat synapse-angle vector."""
        angles = _validated_synapse_vector(
            values,
            self.layer.n_neurons * self.layer.n_inputs,
            name="values",
            value_kind="angles",
        )
        total_loss = 0.0
        for xi, yi in zip(X, y, strict=True):
            prediction = self._forward_probs(xi, values=angles)
            total_loss += float(np.mean((prediction - yi) ** 2))
        return total_loss / float(X.shape[0])

    def parameter_shift_gradient(
        self,
        inputs: NDArray[np.float64],
        target: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Differentiate the MSE with respect to every physical CRy angle.

        Parameters
        ----------
        inputs
            Finite input vector with shape ``(n_inputs,)``; encoding clips
            features into ``[0, 1]`` as in the ordinary layer circuit.
        target
            Finite MSE target vector with shape ``(n_neurons,)``.

        Returns
        -------
        numpy.ndarray
            Exact local-statevector derivative in radians, with shape
            ``(n_neurons, n_inputs)``. The MSE shift rule uses four symmetric
            terms, requiring one base plus eight probes per parameter.
            Probes never change synapse weights, optimiser or saved custody.

        Raises
        ------
        ValueError
            If inputs or targets have incompatible shapes or non-finite values.

        """
        X, y = self._validate_dataset(np.expand_dims(inputs, 0), np.expand_dims(target, 0))
        shape = (self.layer.n_neurons, self.layer.n_inputs)
        values = self._theta_values()
        parameters = [
            Parameter(f"synapse_{ni}_{ii}")
            for ni in range(self.layer.n_neurons)
            for ii in range(self.layer.n_inputs)
        ]

        def objective(flat_values: NDArray[np.float64]) -> float:
            return self._batch_loss(X, y, flat_values)

        result = value_and_parameter_shift_grad(
            objective,
            values,
            parameters=parameters,
            rule=_MSE_SHIFT_RULE,
        )

        return result.gradient.reshape(shape)

    def train_epoch(self, X: NDArray[np.float64], y: NDArray[np.float64]) -> float:
        """One epoch over dataset. Returns mean loss."""
        X, y = self._validate_dataset(X, y)
        self._record_training_data(X)
        total_loss = 0.0
        for xi, yi in zip(X, y, strict=True):
            pred = self._forward_probs(xi)
            total_loss += float(np.mean((pred - yi) ** 2))

            grad = self.parameter_shift_gradient(xi, yi)
            theta_values = np.array(
                [
                    self.layer.synapses[ni][ii].theta
                    for ni in range(self.layer.n_neurons)
                    for ii in range(self.layer.n_inputs)
                ],
                dtype=np.float64,
            )
            parameter_names = tuple(
                f"synapse_{ni}_{ii}"
                for ni in range(self.layer.n_neurons)
                for ii in range(self.layer.n_inputs)
            )
            gradient_payload = GradientResult(
                value=float(np.mean((pred - yi) ** 2)),
                gradient=grad.reshape(-1),
                method="multi_frequency_parameter_shift",
                shift=None,
                coefficient=None,
                evaluations=1 + 2 * len(_MSE_SHIFT_RULE.terms) * grad.size,
                parameter_names=parameter_names,
                trainable=tuple(True for _ in parameter_names),
            )
            updated = self.optimizer.step(theta_values, gradient_payload)
            flat_index = 0
            for ni in range(self.layer.n_neurons):
                for ii in range(self.layer.n_inputs):
                    self._set_synapse_theta(
                        self.layer.synapses[ni][ii],
                        float(updated[flat_index]),
                    )
                    flat_index += 1

        mean_loss = total_loss / len(X)
        self._completed_epochs += 1
        self._loss_history.append(mean_loss)
        return mean_loss

    def train(
        self, X: NDArray[np.float64], y: NDArray[np.float64], epochs: int = 10
    ) -> list[float]:
        """Train for multiple epochs. Returns loss history."""
        epoch_count = self._validate_epochs(epochs)
        history: list[float] = []
        for _ in range(epoch_count):
            history.append(self.train_epoch(X, y))
        return history

    def train_with_diagnostics(
        self,
        X: NDArray[np.float64],
        y: NDArray[np.float64],
        epochs: int = 10,
    ) -> QSNNTrainingRun:
        """Train and return structured convergence plus evaluation evidence."""
        X, y = self._validate_dataset(X, y)
        epoch_count = self._validate_epochs(epochs)
        history = tuple(float(value) for value in self.train(X, y, epochs=epoch_count))
        n_parameters = self.layer.n_neurons * self.layer.n_inputs
        return QSNNTrainingRun(
            loss_history=history,
            diagnostics=_training_diagnostics(history),
            epochs=epoch_count,
            n_samples=int(X.shape[0]),
            learning_rate=float(self.lr),
            parameter_shift_evaluations=epoch_count
            * int(X.shape[0])
            * (1 + 2 * len(_MSE_SHIFT_RULE.terms) * n_parameters),
        )

    def train_with_parameter_shift_descent(
        self,
        X: NDArray[np.float64],
        y: NDArray[np.float64],
        *,
        backend: str = "statevector",
        max_steps: int = 100,
        gradient_tolerance: float = 1e-8,
        value_tolerance: float | None = None,
        target_loss: float | None = None,
        target_loss_tolerance: float = 1e-8,
        min_loss_decrease: float | None = None,
        allow_hardware: bool = False,
    ) -> QSNNParameterShiftDescentRun:
        """Train QSNN synapse angles with full-batch parameter-shift descent.

        This route uses the same auditable optimizer as phase objectives, so
        QSNN training records backend planning, every accepted/rejected line
        search step, total objective evaluations, and a convergence certificate.

        Parameters
        ----------
        X, y
            Finite feature and target matrices with the layer's input/output widths.
        backend
            Requested local gradient backend; unsupported execution refuses.
        max_steps
            Positive maximum number of full-batch optimisation steps.
        gradient_tolerance
            Nonnegative tolerance for the raw or unit-step projected gradient.
        value_tolerance
            Optional nonnegative tolerance for accepted objective changes.
        target_loss
            Optional finite target used only by convergence certification.
        target_loss_tolerance
            Nonnegative tolerance around the requested target loss.
        min_loss_decrease
            Optional nonnegative minimum observed decrease required by the certificate.
        allow_hardware
            Hardware-planning opt-in, preserving the backend's fail-closed boundary.

        Returns
        -------
        QSNNParameterShiftDescentRun
            Bounded final angles, raw objective derivatives, shift evaluation
            counts and certificate. Shift probes are unprojected and read-only;
            only a successful result updates synapses and training-data custody.

        Raises
        ------
        ValueError
            If data, angles or controls are invalid, or the backend is unsupported.

        """
        X, y = self._validate_dataset(X, y)
        original = _validated_synapse_vector(
            self._theta_values(),
            self.layer.n_neurons * self.layer.n_inputs,
            name="values",
            value_kind="angles",
        )
        parameters = [
            Parameter(f"synapse_{ni}_{ii}")
            for ni in range(self.layer.n_neurons)
            for ii in range(self.layer.n_inputs)
        ]

        def objective(values: NDArray[np.float64]) -> float:
            return self._batch_loss(X, y, values)

        training = parameter_shift_gradient_descent(
            objective,
            original,
            parameters=parameters,
            rule=_MSE_SHIFT_RULE,
            bounds=[ParameterBounds(lower=0.0, upper=float(np.pi)) for _ in parameters],
            backend=backend,
            learning_rate=self.lr,
            max_steps=max_steps,
            gradient_tolerance=gradient_tolerance,
            value_tolerance=value_tolerance,
            allow_hardware=allow_hardware,
        )

        certificate = validate_parameter_shift_training(
            training,
            gradient_tolerance=gradient_tolerance,
            target_value=target_loss,
            target_value_tolerance=target_loss_tolerance,
            min_decrease=min_loss_decrease,
        )
        self._set_theta_values(training.final_params)
        self._record_training_data(X)
        return QSNNParameterShiftDescentRun(
            training=training,
            certificate=certificate,
            n_samples=int(X.shape[0]),
            n_parameters=int(original.size),
            backend=training.backend_plan.backend,
        )
