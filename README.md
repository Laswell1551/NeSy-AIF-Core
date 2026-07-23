# NeSy-AIF Core

A scoped, public reference implementation of the core mechanisms in
“Trustworthy and Efficient 6G IoT Agents: A Neuro-Symbolic Active Inference
Framework for Semantic-Enhanced ISAC Networks.”

## Scope

This repository implements the interfaces that connect:

1. probabilistic knowledge-graph beliefs;
2. computable variational free energy (VFE) and expected free energy (EFE);
3. a relation-aware neural policy and explicit real-to-complex action decoding;
4. projection onto power, affine semantic-safety, and second-order-cone (SOC)
   constraints;
5. precision-weighted multi-agent consensus over a shared ontology; and
6. Bayesian-model-reduction-style pruning and controlled ontology expansion.

It is intentionally not a complete release of the Great-X/Sionna training and
evaluation pipeline, third-party baselines, or manuscript seed-level results.
The included demonstration data are synthetic and must not be used as paper
evidence, dispersion estimates, confidence intervals, or p-values.

## Mechanism map

```text
parallel ISAC observation
          |
          v
probabilistic KG belief -- VFE update
          |
          v
relation-aware policy -- EFE scoring -- physical action decode
          |
          v
SOC/affine/power safety projection -- executed action
          |
          +------ sufficient statistics ------+
                                                v
                              precision-weighted consensus + BMR
```

## Quick start

```bash
python -m pip install -e .
python scripts/run_synthetic_demo.py --config configs/demo.yaml
pytest -q
```

The default shield uses SciPy to solve the quadratic projection with explicit
SOC inequalities. Install the optional conic extra for a CVXPY solver backend:

```bash
python -m pip install -e ".[conic]"
```

## Outputs and data integrity

The demo writes `outputs/synthetic_demo_metrics.json`,
`outputs/synthetic_trend.csv`, and `outputs/synthetic_demo.png`. Every generated
artifact contains a synthetic-data label. A fixed seed makes the mechanism
check deterministic; it does not make the demo an empirical replication.

## Reproducibility boundary

See [REPRODUCIBILITY_SCOPE.md](REPRODUCIBILITY_SCOPE.md). This public core
repository supports inspection of the proposed computational interfaces. Any
manuscript-level empirical claim still requires real, authorized evaluation logs
with seed, split, checkpoint, environment, and metric provenance. Trend-shaped
synthetic values are excluded from that evidence chain.

## License and citation

The core reference code is released under the MIT License. Use `CITATION.cff`
for the public software citation metadata associated with the manuscript.
