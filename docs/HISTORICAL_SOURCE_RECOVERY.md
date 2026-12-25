# Source provenance — 26 December 2026 (IST)

- Recovered the original Drive notebook `Avito_CPU_Baselines_33A.ipynb` directly from mounted Drive. Its raw file SHA-256 is recorded in `historical_source/original_source_manifest.json`.
- A source-only copy preserves all 35 code cells byte-for-byte as source text, with outputs, execution counts and original notebook metadata excluded. Each cell is independently SHA-256 verified.
- The 13 previously missing cells (indices 15–24, 32–34, zero-based code-cell indices) are also saved individually. Their source matches the earlier visible editor recovery after removing terminal newline differences. Exact source replaces that earlier copy.
- Phases 3.7, 3.8, 3.9–3.14 and 3.17 are therefore recovered, not reconstructed. The earlier Phase 3.7 reconstructed notebook and original local fragments remain in the package for provenance.
- The separate original manuscript RMSE asymmetry plot script used rounded hard-coded values. The aggregate-driven plotting script is a new artifact. Compare figures against the final manuscript before release.
- Original source export and fresh training report saved privately on Drive under `avito/ad-creative/reproducibility/historical_original_source/`.
- Historical notebook source is preserved for audit only; executing all cells without inspecting them could retrigger training or attempt holdout scoring. Use the separate validation-only replay scripts.
