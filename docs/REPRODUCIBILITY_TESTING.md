# Reproducibility checks — 26 December 2026 (IST)

## Verified fresh runs
- Avito: ten newly initialized neural model fits, two arms (MTP, MTPI) and five paired seeds (42, 17, 73, 101, 202). Each used 196,984 training rows and 39,435 validation rows; eight epochs, batch size 1024, cached original features, PyTorch 2.14.1+cpu, LightGBM 4.6.0. All ten maximum absolute validation-prediction differences were exactly 0.0; every RMSE matched its reference. No original weights loaded.
- Avito: fresh selected secondary LightGBM model fit from archived early/validation base predictions, using the exact locked stack function with holdout computation removed. Validation prediction maximum error 0.0; blend weight 0.6925683906041031, 39,435 validation rows. Original stack source hash verified.
- Avito: independently recomputed all eight validation aggregate scoring rows from archived private predictions on 39,435 listings, within tolerance (absolute 1e-12, relative 1e-10). No new holdout score.
- PetFinder: both classifier variants and matched-swap outputs are byte-identical to all four archived aggregate CSVs using original cached features. Brier: 0.179046968 to 0.166902443 (14,578 listings); no-shared-text variant 0.180648534 to 0.168553536 (14,236 listings).
- Joongna: original sample selection, all 76 cached photos decoded and re-encoded with original CLIP ONNX and MiniLM ONNX encoders, fresh text embeddings and five grouped-fold logistic-regression fits per arm, ten swap draws. Both aggregate CSVs (8 metric rows, 10 swap rows) were byte-identical to archived originals. 160 sampled, 76 usable, 70 groups, 38 sold. Image availability: 38/106 unsold and 38/54 sold. All four original text/model/tokenizer input hashes verified; exact ONNX runtime 1.32.0 and tokenizer 0.22.2 installed in an isolated environment. No new photos were downloaded. The separate 5,899-listing text-only grouped baseline also refitted exactly: AUC 0.6976070851080851, Brier 0.20952395470222596, fold-prior Brier 0.23708073201371266; logged output byte-identical.

## Integrity and archive-based checks
- 35 original source cells SHA-256 verified, including 13 separately recovered exact historical cells.
- 61 archived source/member hashes, 10/10 original frozen-lock hashes in Drive (eight locally distributed), original nine external input hashes verified.
- Synthetic frozen scorer tests: masks, RMSE, MAE, R², seller-cluster confidence intervals and guard conditions.
- Recomputed five-seed gain, SD, mean and win count; temporal RMSE differences and swap penalty arithmetic from archived results.
- See `results/replay/` for machine-readable reports and logs, and `tools/` for the tests.

## Scope and limitations
- All fresh Avito and PetFinder training replays use recovered cached features. Raw image/text feature regeneration from scratch and a clean dependency installation are not verified. Historical exploratory model variants and earlier rolling-origin fits were not all freshly refitted.
- No frozen holdout rescore: the locked protocol specifies a single test scoring. Original frozen results and verified hashes are preserved.
- The full recovered 76-photo Joongna pilot was reproduced, but the complete historical marketplace photo archive was not available. Sample selection remains outcome-dependent; historical individual-photo checksums are unavailable. The pilot is exploratory, not confirmatory; its confidence interval includes zero.
- No private arrays, listing rows, images or weights are included. Public release requires author and license/privacy review; no DOI has been issued.
