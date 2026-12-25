# Avito Multimodal Research

**Beyond Text and Metadata: Incremental Predictive Value and Error Asymmetry of Visual Features in Online Classified Advertisements**

Shivam Chauhan and Rahul — Delhi Technological University

**Research artifact v1.0.0.** Source recovery and cached-feature reproducibility testing completed. All 13 previously missing original code cells were verified against the notebook in Drive. Ten fresh Avito development MLP refits (five paired seeds), plus a fresh secondary LightGBM fit from cached early base predictions, exactly matched every archived validation prediction. Eight validation comparison rows reproduced within numerical tolerance. Both PetFinder classifiers were refitted from cached embeddings, yielding four byte-identical CSVs. No frozen holdout was rescored. The complete Joongna pilot was also rerun from all 76 recovered photographs and the original text/model inputs, yielding two byte-identical CSVs; the separate 5,899-listing text-only baseline also matched exactly. End-to-end Avito and PetFinder raw embedding regeneration remains unverified.

## Directory map

- `notebooks/`: eight original Colab notebooks; see the execution/dependency map below.
- `historical_fragments/`: recovered Phase 3.7 fragments (not standalone scripts).
- `historical_source/`: original source-only notebook (35 exact code cells, no outputs), individual historical cells and verified SHA-256 manifests.
- `results/replay/`: fresh Avito, PetFinder and Joongna replay reports and aggregate scoring evidence.
- `tools/colab_fresh_train_replay.py` and `tools/colab_secondary_stack_replay.py`: reproducibility-only Colab scripts, using private original Drive inputs; the second script uses the existing development namespace from the first.
- `external/`: original external analysis code and pinned package list/input hashes.
- `results/external/`: aggregate external outcome summaries, not raw data.
- `docs/RELEASE_CHECKLIST.md`: missing inputs and release gates.
- `recovered/`: exact archived aggregate results, configs, manifests and final scoring source; plus two temporal aggregate exports.
- `tools/verify_artifacts.py`: dependency-free integrity, arithmetic and syntax checks. Run from the repository root with `python tools/verify_artifacts.py`.
- `figures/`: original plotting source for the sample and architecture; new aggregate-based chart regeneration source (not the exact original plot code).
- `SHA256SUMS`: hash manifest for this review snapshot.

## Avito execution/dependency map

Use the original notebook names and the original Google Drive directory conventions. The exact archived run names are hard-coded in downstream notebooks; do not substitute unrelated outputs or silently change guards.

| Phase | Notebook | Role |
|---|---|---|
| 3.1 | Avito_Colab_Audit_31.ipynb | Raw archive audit, image integrity, temporal partitions and repeat flags |
| 3.2 | Avito_Colab_Features_32.ipynb | Pinned text/image encoders and row-aligned features |
| 3.3A | Avito_CPU_Baselines_33A.ipynb | Development baselines |
| 3.3B | Avito_CPU_Ablations_33B.ipynb | Development paired neural comparisons |
| 3.5 | Avito_Photo_Diagnostics_35.ipynb | Exploratory photograph diagnostics |
| 3.6 | Avito_Adaptive_36.ipynb | Exploratory adaptive comparison |
| 3.7 | historical_source/ (cells 15–16) | Original executed seed-comparison source; ten development refits verified |
| 3.8 | historical_source/ (cells 17–18) | Original stacking source; selected secondary refit verified |
| 3.9–3.14 | historical_source/ (cells 19–24) | Original diagnostic and exploratory analysis code |
| 3.15 | Avito_Protocol_315.ipynb | Frozen pre-test plan and validation replay |
| 3.16 | Avito_Final_316.ipynb | Frozen holdout; archival read-only use if scored archive exists |
| 3.17 | historical_source/ (cells 32–34) | Original rolling-origin robustness and swaps code |

The final holdout was scored once in the original workflow. Do not rerun the locked evaluation or tune against holdout results; reproduce in an isolated copy only after verifying the original manifests and documenting the reproduction as a replay. The notebook contains explicit protections against accidental repeated scoring. See the checklist for dependencies and known gaps.

### Data

Obtain Avito training CSV and image archives from the official Kaggle challenge under its terms. The experiment used the available readable single archive subset (not the entire challenge). No raw listings, seller IDs, embeddings, photos, or model weights are included here. Exact reproduction of the original subset requires the archived input identity and manifest, and may fail on another copy with different file timestamps. Such guards require a documented portability review, not silent removal.

### External experiments

Review `external/methods.md`, then use a clean compatible Python environment and install the pinned requirements. Run the original `external/run.sh` from a separate working copy of that directory; it downloads third-party data/models and checks hashes. No network calls were made during staging. The Joongna pilot was reproduced exactly using the private recovered photo cache. Live-link reconstruction cannot be guaranteed to reproduce historical availability. The repository does not redistribute that cache; use `tools/replay_joongna.sh` with authorized inputs only. Do not download or redistribute third-party materials without permission. See `results/external/RESULTS.md` for the historical aggregates.

Original code and associated documentation are available under the [MIT License](LICENSE). See [Data and third-party materials](DATA_NOTICE.md). The manuscript is not represented as accepted or published.

## Additional checks
Run `python tools/test_scoring.py` for synthetic scoring and archived Phase 3.7 statistics. See `docs/HISTORICAL_SOURCE_RECOVERY.md` and `docs/REPRODUCIBILITY_TESTING.md` for recovery scope, replay results and remaining blockers. The reconstructed Phase 3.7 notebook is not an original executed file. The optional `tools/replay_petfinder.sh` expects private original cached features and raw tables in a new directory, not included in this repository.
