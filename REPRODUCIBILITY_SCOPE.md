# Reproducibility scope

## Included

- Gaussian belief fusion for KG node states and Bernoulli relation beliefs.
- VFE and EFE utilities using computable distributions.
- Relation-aware message passing and action-head sampling.
- Explicit decoding of stacked real actions into complex communication and
  sensing beamformers.
- Euclidean projection subject to power, affine, and SOC constraints.
- Shared-ontology masking and precision-gated multi-agent consensus.
- BMR-style pruning and controlled expansion.
- Deterministic unit tests and a synthetic end-to-end mechanism demo.

## Not included

- Great-X/Unreal Engine assets or the full Sionna environment.
- Proprietary or large training data.
- Full baseline implementations.
- Real seed-level logs underlying manuscript claims.
- A differentiable conic training layer; the reference shield is an
  execution-time solver interface.

## Evidence policy

Files whose names begin with `synthetic_` are demonstrations only. They may be
used to check software interfaces, constraint feasibility, and plotting code.
They may not be copied into the manuscript as measurements, confidence
intervals, significance tests, or latency evidence.

## Full-reproduction extension points

Adapters for a full artifact should implement the observation interface in
`nesy_aif.demo`, replace the synthetic generator with authorized Great-X/Sionna
records, preserve seed-level outputs, and write a provenance manifest containing
commit ID, environment, hardware, seed, configuration hash, and raw-log hashes.

