# Synthetic demo figure contract and QA

- Core conclusion: the repository produces deterministic, trend-shaped demo
  outputs while preserving an explicit boundary from manuscript evidence.
- Evidence chain: panel a exercises an increasing semantic-quality trend;
  panel b exercises a decreasing violation trend; panel c exercises a decreasing
  communication-overhead trend.
- Archetype: quantitative grid with three equal diagnostic panels.
- Backend: Python/matplotlib only.
- Export: 7.2-inch double-column canvas; editable SVG/PDF text; 600-dpi TIFF;
  300-dpi PNG preview; source CSV generated in the same run.
- Integrity: all rows are retained; no missing-data filtering or inferential
  statistics; fixed seed 66403; title, CSV, JSON, and filenames identify the
  outputs as synthetic.
- Reviewer risk: visual similarity to manuscript metrics could be mistaken for
  evidence. Mitigation: the figure-wide warning and repository evidence policy
  prohibit that use.
- Automated preflight: 12 PASS, 2 WARN, 0 FAIL. The sampling warning is a false
  positive caused by `RelationalPolicy.sample`, not row subsampling; every
  generated trend row is exported. The simulated-data warning is intentional
  and is mitigated by the explicit demo-only labels and evidence policy.
