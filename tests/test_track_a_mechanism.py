"""Track A Bigram-PLE pre-flight correctness, causality, accounting, and resume checks."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model import MiniPLE, MiniPLEConfig
from muon import MuonAdamW
from sampled_softmax import CandidateBuilder, pr360_candidate_count
from train import (
    DecayMixtureLoader,
    MemmapTokenLoader,
    all_loader_states,
    evaluate,
    restore_loader_states,
    save_checkpoint,
)


def _tiny_cfg(**overrides) -> MiniPLEConfig:
    params = dict(
        vocab_size=64,
        max_seq_len=48,
        n_layers=2,
        d_model=16,
        d_ff=32,
        n_heads=2,
        n_kv_heads=1,
        head_dim=8,
        local_window=8,
        attention_pattern="GL",
        ple_dim=4,
        attn_backend="sdpa",
        loss_backend="chunked",
        ce_chunk_size=16,
        bigram_bos_id=60,
    )
    params.update(overrides)
    return MiniPLEConfig(**params)


def _init_nonzero_bigram(model: MiniPLE, seed: int = 99) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for block in model.blocks:
            block.attn.out_proj.weight.normal_(0.0, 0.05, generator=g)
            block.mlp.fc2.weight.normal_(0.0, 0.05, generator=g)
        if model.bigram is not None:
            model.bigram.bigram_res_proj.weight.normal_(0.0, 0.05, generator=g)
            model.bigram.bigram_ple_proj.weight.normal_(0.0, 0.05, generator=g)


class BigramPLECorrectnessTests(unittest.TestCase):
    def test_1_exact_parameter_budget_and_optimizer_partitioning(self):
        base = MiniPLE(MiniPLEConfig())
        self.assertEqual(base.num_parameters(), 146_496_016)
        self.assertEqual(
            base.parameter_inventory(),
            {
                "unique_total_during_training": 146_496_016,
                "trainable": 146_496_016,
                "active_per_token": 146_496_016,
                "auxiliary": 0,
                "deployed": 146_496_016,
                "bigram_parameters": 0,
            },
        )

        for mode in ("causal", "unigram_ablation"):
            cfg = MiniPLEConfig(
                bigram_mode=mode,
                bigram_buckets=65_536,
                bigram_dim=192,
                bigram_bos_id=32_759,
            )
            model = MiniPLE(cfg)
            total = sum(p.numel() for p in model.parameters())
            self.assertEqual(total, 159_423_184)
            self.assertEqual(model.num_parameters(), 159_423_184)
            self.assertTrue(131_846_415 <= total <= 161_145_617)
            inv = model.parameter_inventory()
            self.assertEqual(inv["unique_total_during_training"], 159_423_184)
            self.assertEqual(inv["bigram_parameters"], 12_927_168)

        # Verify MuonAdamW parameter-group routing on a tiny Bigram-PLE model.
        tiny = MiniPLE(
            _tiny_cfg(bigram_mode="causal", bigram_buckets=128, bigram_dim=12)
        )
        opt = MuonAdamW(
            tiny, lr=6e-4, muon_lr=8e-4, weight_decay=0.1, betas=(0.9, 0.95)
        )
        muon_group, adamw_group = opt.param_groups
        self.assertEqual(muon_group["kind"], "muon")
        self.assertEqual(muon_group["weight_decay"], 0.1)
        self.assertEqual(adamw_group["kind"], "adamw")
        self.assertEqual(adamw_group["weight_decay"], 0.0)

        muon_names = set(muon_group["param_names"])
        adamw_names = set(adamw_group["param_names"])
        self.assertIn("bigram.bigram_res_proj.weight", muon_names)
        self.assertIn("bigram.bigram_ple_proj.weight", muon_names)
        self.assertIn("bigram.bigram_embedding.weight", adamw_names)
        self.assertIn("bigram.bigram_norm.weight", adamw_names)
        self.assertTrue(muon_names.isdisjoint(adamw_names))

        # Validation guards on invalid combinations.
        with self.assertRaises(ValueError):
            MiniPLEConfig(bigram_mode="off", bigram_buckets=65_536).validate()
        with self.assertRaises(ValueError):
            MiniPLEConfig(bigram_mode="causal", bigram_buckets=0).validate()

    def test_2_step0_zero_init_equivalence_and_two_step_gradient_flow(self):
        torch.manual_seed(1337)
        base = MiniPLE(_tiny_cfg())
        cand = MiniPLE(
            _tiny_cfg(bigram_mode="causal", bigram_buckets=128, bigram_dim=12)
        )
        cand.load_state_dict(base.state_dict(), strict=False)
        base.eval()
        cand.eval()

        x = torch.randint(0, 60, (2, 16), dtype=torch.long)
        y = torch.randint(0, 60, (2, 16), dtype=torch.long)
        with torch.no_grad():
            out_base = base(x, y, return_logits=True)
            out_cand = cand(x, y, return_logits=True)

        self.assertTrue(
            torch.allclose(out_base["logits"], out_cand["logits"], atol=1e-6, rtol=1e-6)
        )
        self.assertAlmostEqual(
            out_base["loss"].item(), out_cand["loss"].item(), places=6
        )

        # Step 1: zero-init projections receive non-zero gradients and move away from zero.
        cand.train()
        opt = MuonAdamW(
            cand, lr=1e-2, muon_lr=1e-2, weight_decay=0.1, betas=(0.9, 0.95)
        )
        loss1 = cand(x, y)
        loss1.backward()
        self.assertGreater(
            cand.bigram.bigram_res_proj.weight.grad.abs().max().item(), 0.0
        )
        self.assertGreater(
            cand.bigram.bigram_ple_proj.weight.grad.abs().max().item(), 0.0
        )
        opt.step()
        opt.zero_grad(set_to_none=True)

        self.assertGreater(cand.bigram.bigram_res_proj.weight.abs().max().item(), 0.0)
        self.assertGreater(cand.bigram.bigram_ple_proj.weight.abs().max().item(), 0.0)

        # Step 2: bigram_embedding now receives finite non-zero gradients and updates.
        emb_before = cand.bigram.bigram_embedding.weight.detach().clone()
        loss2 = cand(x, y)
        loss2.backward()
        emb_grad = cand.bigram.bigram_embedding.weight.grad
        self.assertIsNotNone(emb_grad)
        self.assertTrue(torch.isfinite(emb_grad).all())
        self.assertGreater(emb_grad.abs().max().item(), 0.0)
        opt.step()
        self.assertGreater(
            (cand.bigram.bigram_embedding.weight - emb_before).abs().max().item(), 0.0
        )

    def test_3_strict_causality_and_document_boundary_reset(self):
        torch.manual_seed(7)
        model = MiniPLE(
            _tiny_cfg(bigram_mode="causal", bigram_buckets=128, bigram_dim=12)
        ).double()
        _init_nonzero_bigram(model, seed=11)
        model.eval()

        x = torch.randint(0, 58, (2, 48), dtype=torch.long)
        bos = model.cfg.bigram_bos_id
        x[:, 20] = bos  # Document boundary inside sequence.

        with torch.no_grad():
            ref_logits = model(x)["logits"]

        for t_cut in (1, 17, 21, 32):
            x_mut = x.clone()
            x_mut[:, t_cut:] = (x_mut[:, t_cut:] + 7) % 58
            with torch.no_grad():
                mut_logits = model(x_mut)["logits"]
            max_diff = (ref_logits[:, :t_cut] - mut_logits[:, :t_cut]).abs().max().item()
            self.assertLess(max_diff, 1e-12, f"Future leak at t_cut={t_cut}")

        # Document boundary reset: changing x[:, 19] must not alter bucket at t=20 (which is BOS).
        x_prev_doc = x.clone()
        x_prev_doc[:, 19] = (x_prev_doc[:, 19] + 13) % 58
        b_orig = model.bigram.compute_bucket_ids(x)
        b_prev = model.bigram.compute_bucket_ids(x_prev_doc)
        self.assertTrue(torch.equal(b_orig[:, 20], b_prev[:, 20]))
        # Whereas at non-BOS t=21, changing x[:, 20] or x[:, 18]->t=19 changes causal bucket.
        x_mid = x.clone()
        x_mid[:, 18] = (x_mid[:, 18] + 13) % 58
        b_mid = model.bigram.compute_bucket_ids(x_mid)
        self.assertFalse(torch.equal(b_orig[:, 19], b_mid[:, 19]))

        # Unigram ablation depends ONLY on x[:, t], never on x[:, t-1].
        ablation = MiniPLE(
            _tiny_cfg(bigram_mode="unigram_ablation", bigram_buckets=128, bigram_dim=12)
        )
        u_orig = ablation.bigram.compute_bucket_ids(x)
        u_prev = ablation.bigram.compute_bucket_ids(x_mid)
        self.assertTrue(torch.equal(u_orig[:, 19], u_prev[:, 19]))

    def test_4_incremental_prev_token_ids_equivalence(self):
        torch.manual_seed(21)
        model = MiniPLE(
            _tiny_cfg(bigram_mode="causal", bigram_buckets=128, bigram_dim=12)
        )
        _init_nonzero_bigram(model, seed=23)
        model.eval()

        x = torch.randint(0, 58, (3, 24), dtype=torch.long)
        bos = model.cfg.bigram_bos_id
        x[0, 5] = bos
        x[1, 0] = bos
        x[2, 12] = bos

        full_buckets = model.bigram.compute_bucket_ids(x)

        # Token-by-token incremental computation matching KVGenerator decode loop.
        prev = torch.full((x.size(0), 1), bos, dtype=torch.long)
        step_buckets = []
        for t in range(x.size(1)):
            tok = x[:, t : t + 1]
            step_buckets.append(model.bigram.compute_bucket_ids(tok, prev_token_ids=prev))
            prev = tok
        self.assertTrue(torch.equal(full_buckets, torch.cat(step_buckets, dim=1)))

        # Multi-chunk prefill equivalence ([0:7], [7:16], [16:24]).
        prev = torch.full((x.size(0), 1), bos, dtype=torch.long)
        chunk_buckets = []
        for s, e in ((0, 7), (7, 16), (16, 24)):
            chunk = x[:, s:e]
            chunk_buckets.append(model.bigram.compute_bucket_ids(chunk, prev_token_ids=prev))
            prev = chunk[:, -1:]
        self.assertTrue(torch.equal(full_buckets, torch.cat(chunk_buckets, dim=1)))

    def test_5_frozen_evaluation_invariance_and_aux_separation(self):
        torch.manual_seed(1337)
        model = MiniPLE(
            _tiny_cfg(
                vocab_size=32,
                max_seq_len=8,
                n_layers=2,
                d_model=8,
                d_ff=16,
                n_heads=2,
                n_kv_heads=1,
                head_dim=4,
                local_window=4,
                ple_dim=4,
                bigram_bos_id=29,
                bigram_mode="causal",
                bigram_buckets=64,
                bigram_dim=8,
            )
        )
        _init_nonzero_bigram(model, seed=5)
        model.train()

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "val.bin"
            tokens = np.arange(4 * 8 + 1, dtype=np.uint16) % 32
            tokens.tofile(path)
            x = torch.from_numpy(tokens[:32].astype(np.int64)).reshape(4, 8)
            y = torch.from_numpy(tokens[1:33].astype(np.int64)).reshape(4, 8)
            with torch.no_grad():
                model.eval()
                logits = model(x)["logits"]
                expected = F.cross_entropy(
                    logits.reshape(-1, 32).float(), y.reshape(-1)
                ).item()
                model.train()

            for batch_size in (1, 2, 4):
                loader = MemmapTokenLoader(
                    path, batch_size, 8, torch.device("cpu"), seed=1337
                )
                loader.next_batch()
                old_state = loader.state_dict()
                actual = evaluate(model, loader, 4, torch.device("cpu"), torch.float32)
                self.assertAlmostEqual(actual, expected, places=5)
                self.assertEqual(loader.state_dict(), old_state)
                self.assertTrue(model.training)

    def test_6_token_accounting_and_save_resume_determinism(self):
        # Exact 3B token budget & mixture-cycle checks.
        tokens_per_step = 20 * 2048 * 4
        stage1_steps = 2_100_000_000 // tokens_per_step
        decay_steps = 900_000_000 // tokens_per_step
        mix_start_steps = 1_500_000_000 // tokens_per_step
        total_steps = stage1_steps + decay_steps
        self.assertEqual(tokens_per_step, 163_840)
        self.assertEqual(total_steps, 18_310)
        self.assertEqual(total_steps * tokens_per_step, 2_999_910_400)
        self.assertEqual(
            (stage1_steps - mix_start_steps) * 4 % len(DecayMixtureLoader.stable_pattern),
            0,
        )
        self.assertEqual(
            decay_steps * 4 % len(DecayMixtureLoader.cooldown_pattern),
            0,
        )

        # Save/resume determinism over 4 steps (uninterrupted) vs 2 + resume + 2 steps.
        def _run_segment(data_dir: Path, ckpt_path: Path | None, steps: int, resume_from: Path | None = None):
            torch.manual_seed(1337)
            np.random.seed(1337)
            cfg = _tiny_cfg(
                vocab_size=64,
                max_seq_len=8,
                bigram_mode="causal",
                bigram_buckets=64,
                bigram_dim=8,
                bigram_bos_id=60,
            )
            device = torch.device("cpu")
            ckpt = None
            if resume_from is not None:
                ckpt = torch.load(resume_from, map_location="cpu", weights_only=False)
                cfg = MiniPLEConfig.from_checkpoint(ckpt["model_config"])
            model = MiniPLE(cfg).to(device)
            opt = MuonAdamW(
                model, lr=1e-3, muon_lr=1e-3, weight_decay=0.1, betas=(0.9, 0.95)
            )
            scaler = torch.amp.GradScaler("cpu", enabled=False)

            s1 = MemmapTokenLoader(data_dir / "s1.bin", 2, 8, device, 1347)
            dl2 = MemmapTokenLoader(data_dir / "dl2.bin", 2, 8, device, 1357)
            dqa = MemmapTokenLoader(data_dir / "dqa.bin", 2, 8, device, 1367)
            dst = MemmapTokenLoader(data_dir / "dst.bin", 2, 8, device, 1377)
            val = MemmapTokenLoader(data_dir / "val.bin", 2, 8, device, 1387)
            mix = DecayMixtureLoader(dl2, dqa, dst)
            builder = CandidateBuilder(64, candidate_counts=(32,))

            start_step = 0
            if ckpt is not None:
                model.load_state_dict(ckpt["model"])
                opt.load_state_dict(ckpt["optimizer"])
                scaler.load_state_dict(ckpt["scaler"])
                restore_loader_states(
                    ckpt["loader_states"], s1, mix, dl2, val, builder
                )
                torch.set_rng_state(ckpt["torch_rng"])
                np.random.set_state(ckpt["numpy_rng"])
                start_step = int(ckpt["step"]) + 1

            model.train()
            last_loss = None
            for step in range(start_step, steps):
                opt.zero_grad(set_to_none=True)
                req_p = pr360_candidate_count(step, 4, 64)
                x, y, cpu_y = s1.next_batch(return_cpu_targets=True)
                cand_np, pos_np, _ = builder.build(req_p, cpu_y)
                if cand_np is not None:
                    loss = model(
                        x,
                        y,
                        sampled_candidates=torch.from_numpy(cand_np),
                        sampled_targets=torch.from_numpy(pos_np),
                    )
                else:
                    loss = model(x, y)
                last_loss = float(loss.item())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

                if ckpt_path is not None and step == 1:
                    states = all_loader_states(s1, mix, dl2, val, builder)
                    save_checkpoint(
                        ckpt_path,
                        model,
                        opt,
                        step,
                        states,
                        type("Args", (), {"weight_decay": 0.1, "beta1": 0.9, "beta2": 0.95})(),
                        {"step": step},
                        scaler,
                    )
            return model.state_dict(), builder.state_dict(), s1.state_dict()["pos"], last_loss

        with tempfile.TemporaryDirectory() as directory:
            d = Path(directory)
            rng = np.random.default_rng(42)
            for fname in ("s1.bin", "dl2.bin", "dqa.bin", "dst.bin", "val.bin"):
                (rng.integers(0, 64, size=256, dtype=np.uint16)).tofile(d / fname)

            uninterrupted_sd, u_builder, u_pos, u_loss = _run_segment(d, None, 4)
            ckpt_file = d / "mid.pt"
            _run_segment(d, ckpt_file, 2)
            resumed_sd, r_builder, r_pos, r_loss = _run_segment(
                d, None, 4, resume_from=ckpt_file
            )

            self.assertEqual(u_builder, r_builder)
            self.assertEqual(u_pos, r_pos)
            self.assertAlmostEqual(u_loss, r_loss, places=6)
            for k in uninterrupted_sd:
                self.assertTrue(
                    torch.allclose(uninterrupted_sd[k], resumed_sd[k], atol=1e-6, rtol=1e-6),
                    f"Mismatch after resume in {k}",
                )


if __name__ == "__main__":
    unittest.main()
