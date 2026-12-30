# QEC Decoder Boundary

This page records the shipped quantum-error-correction decoder surfaces and the
decoder families that are intentionally not claimed.

## Shipped Decoders

### Toric Control Decoder

`scpn_quantum_control.qec.control_qec.MWPMDecoder` implements minimum-weight
perfect matching for the toric surface-code model used by `ControlQEC`.

Production path:

```python
import numpy as np

from scpn_quantum_control.qec import ControlQEC

qec = ControlQEC(distance=3)
err_x, err_z = qec.simulate_errors(0.005, rng=np.random.default_rng(7))
syn_z, syn_x = qec.get_syndrome(err_x, err_z)
success = qec.decode_and_correct(err_x, err_z)
```

The primal path decodes vertex syndromes for X-error correction. The dual path
decodes plaquette syndromes for Z-error correction. Residual syndromes and
non-trivial toric homology cycles are rejected by `decode_and_correct`.

A residual without a syndrome is harmless when stabilizers generate it:
plaquettes for an X residual, vertex stars for a Z residual. The two residuals
therefore cross different seams. The tests decide all 1,024 such chains of the
distance-3 code for each kind and compare the answer with the 256 that
stabilizers generate. Up to release 1.4.1 both residuals were tested at the seams
of X residuals: for Z residuals 192 harmless chains counted as failures and 192
logical failures as successes.

For lattice dimension `d`, the wrapper allocates `2*d**2` data qubits and
returns two `d**2`-entry syndromes. Error and correction vectors are binary
`int8` arrays. The low-level constructor does not enforce a distance bound;
callers are responsible for choosing a positive dimension that represents the
intended toric code. The focused decoder evidence exercises `d=3` and `d=5`.

Optional K_nm weighting rescales the toric Manhattan distance used by matching.
For an in-range stabilizer pair `(u, v)`, the matching cost is
`int(base_distance / (1 + K[u, v]))`, clamped to at least one. The matrix changes
pair selection but not the deterministic Manhattan correction path; callers
must provide a square, indexable matrix with suitable finite values. It is a
weighting heuristic for the toric decoder, not a new decoder family.

Valid periodic-code syndromes have even defect parity. The low-level decoder
duplicates the first defect for an odd input to keep matching deterministic;
`ControlQEC` then recomputes both syndromes and returns `False` if correction
did not clear them. This compatibility path is not a boundary-aware decoder.

### Surface-Code UPDE Scaffold (Not a Decoder)

`scpn_quantum_control.qec.surface_code_upde.SurfaceCodeUPDE` is a circuit and
resource scaffold, not a third decoder. It allocates rotated-surface-code-shaped
patch registers and appends proxy encoding fan-out, distributed physical RZ/RZZ
layers, and X/Z ancilla interactions. Its circuit contains no measurements,
resets, classical syndrome bits, decoder invocation, or correction feedback.

The distributed rotations are not established fault-tolerant logical gates,
and the inter-patch RZZ layer is not an ancilla-mediated lattice-surgery
merge-and-split protocol. The scaffold is suitable for qubit accounting and
circuit-structure analysis only. Its default frequency dependency covers every
requested oscillator by periodically extending the canonical 16-entry table;
entries beyond 16 are synthetic repeats, not new Paper 27 measurements.

### Biological Graph Decoder

`scpn_quantum_control.qec.biological_surface_code.BiologicalMWPMDecoder` maps
edge-local Z errors on a biological coupling graph to X-stabiliser syndromes and
matches graph defects by weighted shortest paths.

Production path:

```python
import numpy as np

from scpn_quantum_control.qec import BiologicalMWPMDecoder, BiologicalSurfaceCode

K = np.array(
    [
        [0.0, 1.0, 0.0, 1.0],
        [1.0, 0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0, 1.0],
        [1.0, 0.0, 1.0, 0.0],
    ],
    dtype=float,
)
code = BiologicalSurfaceCode(K)
decoder = BiologicalMWPMDecoder(code)
z_errors = np.zeros(code.num_data, dtype=np.int8)
correction, residual = decoder.decode_and_apply(z_errors)
```

When the Rust extension is available, bounded defect sets use
`biological_decode_z_errors` for exact MWPM. Larger defect sets fall back to the
Python NetworkX path and expose the selected backend through
`last_decoder_backend`.

## Explicit Non-Claims

- No union-find decoder is implemented or exported.
- No MWPM decoder with explicit rough-boundary absorption is implemented for
  the biological graph code.
- No hardware syndrome-extraction controller, lattice-surgery planner, or
  provider-native QEC runtime is implemented.
- No claim is made that biological systems perform literal quantum error
  correction.

The biological graph decoder therefore fails closed when any connected
component has odd syndrome parity. That error means the current graph decoder
cannot match all defects without a boundary model; it is not silently converted
into a correction.

## Related Surfaces

- [`API Overview`](api.md#qec)
- [`Multi-Scale Quantum Error Correction`](multiscale_qec.md)
- [`DLA-Protected Logical Synchronisation`](dla_protected_subspace.md)
- [`Rust Engine`](rust_engine.md)
