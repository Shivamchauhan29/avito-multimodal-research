# Release checklist — research artifact v1.0.0

## Completed
- [x] Recovered eight original notebooks, two historical fragments, external source and historical aggregates.
- [x] Inspected original Drive audit, feature, validation, frozen and final archives, and earlier temporal prediction archives.
- [x] Verified 10/10 frozen-lock checksums in Drive against the original manifest; eight archived code files independently checked in this package.
- [x] Extracted 61 original small archive members; retained their SHA-256 hashes. Exported two temporal aggregate CSVs from archived outcomes.
- [x] Recomputed the four earlier-window RMSE differences from archived predictions; did not train or rescore the frozen holdout.
- [x] Recorded encoder IDs/revisions, feature generation versions, split dates/counts, seeds, and frozen protocol.
- [x] Locally checked CSV gain arithmetic, intervals, code syntax and source hashes.
- [x] Excluded raw datasets/photos, row-level predictions and IDs, feature arrays, checkpoints and weights, credential files.
- [x] Preserved two original illustration scripts and created new plotting code from recovered aggregates.

- [x] Recovered original Phase 3.7 generator; rebuilt fragments byte-for-byte and assembled reconstructed notebook.
- [x] Refitted both PetFinder classifiers in an isolated cached-feature replay; all four aggregate CSVs byte-identical.
- [x] Synthetic scorer checks and independent Joongna sample counts passed.
- [x] Replayed the full recovered Joongna photo pilot, including fresh embeddings and model fits; both aggregate CSVs byte-identical; separate text-only baseline log also byte-identical.

- [x] Recovered 35 exact original notebook code cells, including all 13 previously missing historical cells.
- [x] Ten fresh primary Avito refits and selected secondary stack reproduced archived validation predictions exactly.
- [x] All eight development validation scoring rows reproduced within tolerance.

## Scope limitations and publication follow-up
- [ ] Full standalone end-to-end replay from raw image/text inputs; not necessary for the completed cached-feature verification. Earlier Avito exploratory refits remain unverified. Joongna full marketplace photo coverage is unavailable, but the recovered pilot replay passed.
- [ ] Verify private split identity, availability of exact original image archive, full dependencies and compatibility on a clean environment. No end-to-end clean Avito/PetFinder rerun has been conducted. Do not silently bypass original file identity guards.
- [ ] Review all manuscript numerical statements against archived tables. Current verification covers the primary, secondary, temporal and external aggregate arithmetic, not every narrative claim.
- [ ] Compare regenerated plots with the final Overleaf figures and finalize figure-source provenance.
- [x] Release and MIT licensing approved by the authors through the corresponding project owner; automated credential-pattern and row-data checks completed. Third-party source materials remain subject to their own terms. 
- [ ] Archive the GitHub release on Zenodo and cite its version-specific DOI. No DOI has been issued for this snapshot.

## Main evidence
- Frozen plan, exact holdout scorer and final aggregate: recovered/phase_3_16/Avito_Final_316/.
- Encoder and split metadata: recovered/phase_3_2/.
- Earlier windows and swaps: recovered/phase_3_17/.
- External exploratory validation: results/external/ (different outcomes, not direct Avito replication).
- Original private Drive recovery archive: Avito_Artifact_Recovery_20261225T152554Z.zip, SHA-256 af9426e67e8a2d3bdec1a280bb504980eba27555ff1d4d8d22b59ef0f2b3f41d.

No private prediction arrays are distributed. The manifest records their hashes only. The original Drive runs remain unchanged.
