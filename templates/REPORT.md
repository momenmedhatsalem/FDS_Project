# Causal Bigram Token Memory (`Bigram-PLE`) for Equal-Token Pretraining (MiniPLE Track A)

**Authors:** Momen Medhat (2319133, `momenmedhat.mm@gmail.com`), Yakov Zagranichny (2236826, `zagranichnyy.2236826@studenti.uniroma1.it`), Rasul Novruzov (2308805, `rasulnovruzov2005@gmail.com`) — Sapienza University of Rome, Foundations of Data Science.

## Question and claim

- **Track:** Track A — Quality at equal tokens (`2,999,910,400` predicted tokens, scratch initialization, `seed = 1337`).
- **Hypothesis:** Augmenting MiniPLE's purely unigram Per-Layer Embedding (`PLE-64`) with a strictly causal hashed bigram embedding table (`B = 65,536`, `d_bi = 192`, with `<|bos|>` document-boundary reset) projected via zero-initialized adapters into the layer-0 residual stream and all 18 PLE streams improves sample efficiency and lowers full-vocabulary validation cross-entropy.
- **Claim supported by evidence:** At exactly `2,999,910,400` tokens on canonical `data-3b-v1`, **`Bigram-PLE` achieves `2.996222` frozen validation CE (PPL `20.010`)**, improving over our fresh hardware-matched Control (`3.010630`) by **`-0.014408` nats** (`-0.290` PPL) and over the supplied Canonical 3B reference (`3.008244`) by **`-0.012022` nats**. Our iso-parameter **Unigram-Hash Ablation** (`159,423,184` params, hashing `(x_t, x_t)`) reaches `3.007987` (`-0.002643` vs. Control), isolating **`-0.011765` nats (81.7% of total gain)** specifically to causal `(x_{t-1}, x_t)` bigram composition rather than extra embedding capacity.

## Method

Standard `MiniPLE` v2 (`146,496,016` unique parameters) dedicates `38,486,656` parameters (`ple_embedding` + `ple_context_proj`, 26.3% of the model) to unigram lookup conditioned solely on the current token `x_t`. We add `CausalBigramMemory` (`+12,927,168` params → **`159,423,184`** total, within `131,846,415–161,145,617`):
- **Deterministic hash:** `h(x_{t-1}, x_t) = ((36313 * prev) ^ (27191 * cur)) % 65536` in `int64`, resetting `prev = 32759` (`<|bos|>`) at `t = 0` and wherever `cur == 32759` so packed document boundaries never leak cross-document bigrams.
- **Parameters & optimizer routing:** `bigram_embedding` (`65,536 × 192 = 12,582,912`) and `bigram_norm` (`192`) route to fused `AdamW` (`lr = 6e-4, wd = 0.0`); zero-initialized `bigram_res_proj` (`192 × 640 = 122,880`) and `bigram_ple_proj` (`192 × 1,152 = 221,184`) route to `Muon` (`muon_lr = 8e-4, wd = 0.1`).
- **Fixed variables:** Canonical `data-3b-v1` corpus (all 6 SHA256s matching `baselines/3b/data.sha256`), frozen tokenizer & validation, `seed = 1337`, `20 × 2048 × 4 = 163,840` tokens/step, `18,310` steps, WSD schedule, `pr360` sampled softmax with full-softmax cooldown, BF16 + FlashAttention-2 + Liger + `torch.compile`.

## Reproduction

- **Repository & revision:** `momenmedhatsalem/FDS_Project` (`cc0179c`, forked from `spindro/miniple-challenge@99aa2da`).
- **Pre-flight checks:** `python3 scripts/check_starter.py` (PASS), `python3 scripts/verify_artifacts.py --checkpoints none` (PASS), `python -m unittest discover -s tests -v` (**50/50 PASS**, including 6 dedicated checks in `tests/test_track_a_mechanism.py`: parameter budget & optimizer groups, step-0 zero-init equivalence + 2-step gradient flow, FP64 causality & `<|bos|>` reset, incremental `prev_token_ids` equivalence, batch-size eval invariance, and 4-step vs. `2+2` save/resume determinism).
- **Commands (3 matched `1× RTX 3090` instances on Vast.ai host `151.237.25.16`, CUDA 12.8, PyTorch 2.8.0+cu128, FlashAttention 2.8.3.post1, Liger 0.8.4):**
  - Control: `GPU_ID=0 OUT_DIR=runs/control_3b_s1337 bash scripts/train.sh`
  - Candidate: `GPU_ID=0 OUT_DIR=runs/candidate_3b_s1337 BIGRAM_MODE=causal BIGRAM_BUCKETS=65536 BIGRAM_DIM=192 bash scripts/train.sh`
  - Ablation: `GPU_ID=0 OUT_DIR=runs/ablation_3b_s1337 BIGRAM_MODE=unigram_ablation BIGRAM_BUCKETS=65536 BIGRAM_DIM=192 bash scripts/train.sh`
  - Evaluation: `scripts/evaluate_loss.py --batch-size 20` and `scripts/evaluate.py --batch-size 16` (no `--limit`, `truncated_requests = 0`).

## Results

| Configuration | Total / trainable params | Consumed tokens | Fixed CE ↓ | ΔCE vs Ctrl | PPL ↓ | HellaSwag (`acc_norm`) | PIQA (`acc`) | ARC-Easy (`acc`) | ARC-C (`acc_norm`) | GPU-h | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Control (Baseline) | `146,496,016` | `2,999,910,400` | `3.010630` | `0.000000` | `20.300` | `32.92 ± 0.47` | `63.60 ± 1.12` | `53.75 ± 1.02` | `26.11 ± 1.28` | `10.25` | `19.25 GiB` |
| Ablation (`Unigram-Hash`) | `159,423,184` | `2,999,910,400` | `3.007987` | `-0.002643` | `20.247` | `33.04 ± 0.47` | `64.64 ± 1.12` | `52.36 ± 1.02` | `26.45 ± 1.29` | `10.36` | `19.53 GiB` |
| **Candidate (`Bigram-PLE`)** | **`159,423,184`** | **`2,999,910,400`** | **`2.996222`** | **`-0.014408`** | **`20.010`** | **`33.42 ± 0.47`** | `64.47 ± 1.12` | `52.15 ± 1.03` | `25.26 ± 1.27` | `10.52` | `19.53 GiB` |
| *Supplied Canonical 3B Ref* | *`146,496,016`* | *`2,999,910,400`* | *`3.008244`* | *-0.002386* | *`20.252`* | *`32.60 ± 0.47`* | *`64.85 ± 1.11`* | *`54.63 ± 1.02`* | *`26.37 ± 1.29`* | *`10.58`* | *—* |

- **Trainer vs. frozen batch-20 evaluator CE delta:** `0.000000` on all 3 runs.
- **Stage-wise validation CE:** At step `1,000` (`164M` tok), `Bigram-PLE` (`3.8854`) briefly trails Control (`3.8712`) due to zero-init warmup; by step `9,000` (`1.47B` tok) it leads (`3.2468` vs. `3.2589` / `3.2573`), widening to `3.1758` vs. `3.1908` / `3.1877` at step `12,750` (`2.09B` tok), and finishing at `2.996222`.

## Interpretation

The Unigram-Hash ablation isolates the causal mechanism cleanly: raw capacity (`+12.93M` params) explains at most `18.3%` (`-0.0026` nats) of the gain, whereas causal `(x_{t-1}, x_t)` bigram context accounts for `81.7%` (`-0.0118` nats). On downstream benchmarks, `Bigram-PLE` improves HellaSwag (`+0.50%` vs. Control, `+0.82%` vs. Canonical Ref) and PIQA (`+0.87%` vs. Control), while ARC-Easy/Challenge remain within ~1–1.5 standard errors—consistent with local n-gram memory aiding lexical fluency and continuation likelihood more than abstract science QA at 3B tokens.

## Cost and limitations

- **Total billed compute:** **`$7.12` USD** (`31.13` training GPU-hours across 3× RTX 3090 at `$0.214/hr` plus setup, evals, and transfer). One failed compile attempt on GPU 1 (`cache_size_limit = 8`, 4 min) was diagnosed, fixed in `muon.py` (`de32ff6`), and auto-stopped cleanly.
- **Limitations:** Single seed (`1337`), public 262k L2 dev holdout, and `B = 65,536` hash collisions on rare bigrams.
- **Next discriminating experiment:** Replicate Control vs. `Bigram-PLE` across seeds `1338` and `1339`, and test trading `ple_dim` `64 → 48` for a strictly iso-parameter (`146.5M`) `Bigram-PLE`.

## Artifact index and references

- **Checkpoints (SHA256):**
  - `candidate_3b_s1337/final_l3_mix.pt`: `37808ca34077391e32bf4718de91a1fa9ead14d4483dd01f404fd9b43df8a322`
  - `control_3b_s1337/final_l3_mix.pt`: `195f017ebe85f43f8dfe043cd4c71a6e2ed50fa0b9ae058c86b5cd0f995b1b9d`
  - `ablation_3b_s1337/final_l3_mix.pt`: `ef82ab693ff93e3470e802e12a6d806b823a881fd79f6980520878832260e26b`
- **Plots & tables:** `results_bundle/analysis/figures/{val_ce_overlay,train_objectives_split}.{pdf,png}`, `results_bundle/analysis/tables/summary_metrics.{md,tex}`.
- **References:** `spindro/miniple-challenge`, `KellerJordan/modded-nanogpt` (PR #360), Roy et al. (2022) N-Grammer, Liu et al. (2025) Moonlight/Muon, Dao (2023) FlashAttention-2, `EleutherAI/lm-evaluation-harness@d6de816`.
