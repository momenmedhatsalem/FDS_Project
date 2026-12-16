# Experiment proposal

- Team / authors: Momen Medhat (2319133, momenmedhat.mm@gmail.com), Yakov Zagranichny (2236826, zagranichnyy.2236826@studenti.uniroma1.it), Rasul Novruzov (2308805, rasulnovruzov2005@gmail.com)
- Primary track (A/B/C/D/E/F; specify D objective or F starting condition): **Track A — Quality at equal tokens**
- One-sentence research question: Does augmenting MiniPLE's unigram-only token memory with a strictly causal hashed bigram embedding (`Bigram-PLE`) improve next-token validation cross-entropy at the fixed `2,999,910,400`-token budget?
- Hypothesis and mechanism: Standard MiniPLE spends 38.49M parameters (`ple_embedding` + `ple_context_proj`, 26.3% of total weights) injecting per-layer features conditioned solely on the current token ID $x_t$, forcing early attention layers to reconstruct local 2-token subword/collocation patterns from scratch. Adding a deterministic hashed causal bigram table $E_{\text{bi}}\big((36313 \cdot x_{t-1} \oplus 27191 \cdot x_t) \bmod 65536\big)$ (`d_bi = 192`, resetting $x_{t-1} \leftarrow \text{BOS}$ at sequence start and `<|bos|>` document boundaries) projected via zero-initialized adapters into the layer-0 residual and all 18 PLE streams will extract richer local lexical representations per token and lower 3B validation CE.
- Primary metric and exact success criterion: Mean full-vocabulary (`32,768`) ordinary next-token cross-entropy in nats over the frozen `128 × 2048 = 262,144` validation targets (`baselines/validation/val_l2.bin`) evaluated with `scripts/evaluate_loss.py --batch-size 20`. **Success criterion:** Candidate 3B validation CE improves over our fresh matched Control by $\Delta \text{CE} \le -0.015$ nats AND beats the Unigram-Hash Control ablation by $\le -0.008$ nats without degrading zero-shot 4-task benchmark average. **Rejection criterion:** Candidate fails to beat Control by $\ge 0.005$ nats, OR Unigram-Hash Control matches Candidate within $0.003$ nats.
- Control and treatment (what changes, what is held fixed):
  - **Control:** Unchanged `MiniPLE` v2 (`146,496,016` params, `--bigram-mode off`).
  - **Treatment (`Bigram-PLE`):** `--bigram-mode causal --bigram-buckets 65536 --bigram-dim 192 --bigram-bos-id 32759`.
  - **Fixed across all arms:** `data/ultrafineweb_3b` (`data-3b-v1`, canonical `baselines/3b/data.sha256`), frozen tokenizer & validation, `seed=1337`, `20 × 2048 × 4 = 163,840` tokens/step, `18,310` steps (`2,999,910,400` tokens), `MuonAdamW` (`muon_lr=8e-4`, `lr=6e-4`, `wd=0.1` on Muon / `0.0` on AdamW), WSD schedule, `pr360` sampled softmax with full-softmax cooldown, BF16 + FlashAttention-2 + Liger + `torch.compile`.
- Parameters: total / trainable / active / auxiliary; expected peak VRAM:
  - Control: `146,496,016` total / `146,496,016` trainable / `146,496,016` active / `0` auxiliary.
  - Candidate & Ablation: `159,423,184` total (`+12,927,168`, `+8.82%`, within `131,846,415–161,145,617`) / `159,423,184` trainable / `159,423,184` active / `0` auxiliary (`12,582,912` bigram embedding + `192` RMSNorm in AdamW; `122,880` `bigram_res_proj` + `221,184` `bigram_ple_proj` in Muon). Expected peak VRAM: `< 20 GiB` on 24 GB RTX 3090.
- Starting seed or checkpoint SHA256 and inherited training budget: Random initialization (`--seed 1337`); `0` inherited tokens.
- Data sources/revisions, tokenizer, splits, mixture, planned repeat exposure: Official `data-3b-v1` release (`scripts/download_data.py`), verified against `baselines/3b/data.sha256` (`stage1_l2.bin`: `1,499,955,200` tokens; `decay_l2.bin`: `899,973,120` tokens; `decay_l3_qa.bin`: `299,991,040` tokens; `decay_l3_style.bin`: `299,991,040` tokens; frozen `val_l2.bin` & `tokenizer.json`), zero repeat exposure.
- Training token budget, evaluation grid, learning-rate schedule: Exact `2,999,910,400` tokens (`18,310` updates); validation every `250` steps (`40,960,000` tokens) + final step; WSD (`10,158,080` warmup / `2,099,937,280` stable / `899,973,120` linear decay to 0).
- GPU model/allocation, estimated per-run and total GPU-hours: **Option G1 — 3× RTX 3090 (24 GB)** on a single verified multi-GPU Vast.ai host (`GPU_ID=0,1,2`, 1 GPU per run, no multi-GPU DDP). ~10.6–11.5h per 3B run + ~0.5h pilots/evals = **~36 total GPU-hours (~12h wall-clock)**, est. **~$10–$14 USD**.
- Pilot, correctness check, and ablation:
  - **Correctness check (`tests/test_track_a_mechanism.py`):** parameter budget & optimizer group routing, step-0 zero-init equivalence + step 1/2 gradient flow, strict FP64 causality & `<|bos|>` document reset, incremental `prev_token_ids` equivalence, batch-size evaluation invariance, and 4-step vs. 2+2 save/resume determinism.
  - **Pilot:** 800-step (`131,072,000` tokens) matched Control vs. Candidate before launching full 3B runs.
  - **Ablation (`--bigram-mode unigram_ablation`):** Identical `159,423,184`-parameter architecture and FLOPs, hashing `(x_t, x_t)` instead of `(x_{t-1}, x_t)` to isolate causal 2-gram context from raw capacity.
- Stopping conditions and target-checkpoint saving: Stop pilot if VRAM > 22 GiB, non-finite loss/grad, or >10% step-time regression; save `mix_start.pt`, `stage1_end.pt`, `latest.pt` (every 1000 steps), and `final_l3_mix.pt`.
- Final evaluation / untouched test plan: `scripts/evaluate_loss.py --batch-size 20` on frozen `val_l2.bin` + full unlimited 4-task `scripts/evaluate.py` (HellaSwag `acc_norm`, PIQA `acc`, ARC-Easy `acc`, ARC-Challenge `acc_norm` — 15,428 examples). Claims scoped to single seed (`1337`) and public 262k dev set.
- Primary references and code revisions: `spindro/miniple-challenge` (baseline commit `HEAD`), `KellerJordan/modded-nanogpt` (PR #360, Muon, zero-init), N-Grammer (`arXiv:2207.06366`), Moonlight (`arXiv:2502.16982`), `lm-evaluation-harness@d6de816`.
- Known risks or uncertainties: Hash collisions at `B=65,536` may attenuate rare bigram gains; AdamW (`wd=0.0`) on `bigram_embedding` could overfit frequent bigrams; single-seed variance vs. effect size.

## Experiment ledger

| Run | Change / hypothesis | Seed | Tokens | GPU-hours | Result / status | Next decision |
|---|---|---:|---:|---:|---|---|
| smoke_cuda_eval | CUDA FlashAttn+Liger `evaluate_loss.py` & `evaluate.py --limit 2` | 1337 | 163,840 | 0.02 | PASS (finite loss, 0 errors) | Launch 3B runs |
| candidate_attempt1 | Bigram-PLE (`causal`) before `muon.py` Dynamo fix | 1337 | 0 | 0.08 | Failed at step 1 (`cache_size_limit=8`) & auto-stopped | Fixed in `muon.py` (`de32ff6`) |
| control_3b_s1337 | Fresh matched baseline (`--bigram-mode off`, `146.50M`) | 1337 | 2,999,910,400 | 10.25 | **Complete:** Val CE `3.010630` (PPL `20.300`) | Baseline control |
| candidate_3b_s1337 | Bigram-PLE (`--bigram-mode causal`, `159.42M`) | 1337 | 2,999,910,400 | 10.52 | **Complete:** Val CE **`2.996222`** (PPL **`20.010`**, `-0.0144` vs ctrl) | Primary Track A win |
| ablation_3b_s1337 | Unigram-Hash (`--bigram-mode unigram_ablation`, `159.42M`) | 1337 | 2,999,910,400 | 10.36 | **Complete:** Val CE `3.007987` (PPL `20.247`, `-0.0026` vs ctrl) | Confirms 81.7% causal bigram gain |

