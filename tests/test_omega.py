import os
import random
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmarks"))

import torch
from omega import (OmegaConfig, OmegaIndustrial, Grimoire,
                   StructureRegistry, NoveltyArchive, CurriculumScheduler,
                   _rpn_depths, crossover_rpn, tournament_replace,
                   run_duffing)


class TestOmega(unittest.TestCase):
    def test_lru_eviction(self):
        r = StructureRegistry(max_cache_size=2)
        r.add_to_cache([1, 2], {'v': 1})
        r.add_to_cache([3, 4], {'v': 2})
        r.add_to_cache([5, 6], {'v': 3})
        self.assertEqual(len(r.oracle_cache), 2)
        self.assertIsNotNone(r.check_cache([5, 6]))
        self.assertIsNone(r.check_cache([1, 2]))
        r.add_to_graveyard([1, 2])
        self.assertTrue(r.is_graveyard([1, 2]))
        self.assertEqual(r.graveyard[r.get_hash([1, 2])], [1, 2])

    def test_crossover_valid(self):
        rng = random.Random(0)

        def expr(depth):
            if depth == 0:
                return [rng.choice([1, 2, 3, 4, 5, 6])]
            return (expr(depth - 1) + expr(depth - 1)
                    + [rng.choice([7, 8, 9, 10])])

        for _ in range(100):
            a, b = expr(3), expr(3)
            c = crossover_rpn(a, b, rng, max_len=40)
            d = _rpn_depths(c)
            self.assertTrue(d and d[-1] == 1, (a, b, c, d))
            self.assertGreaterEqual(min(d), 0)

    def test_archive_protection(self):
        a = NoveltyArchive(bins=8, protection_generations=3)
        a.add([1, 6, 8], 0.01, 0)
        self.assertTrue(a.is_protected([1, 6, 8], 2))
        self.assertFalse(a.is_protected([1, 6, 8], 4))
        a.prune(4)
        self.assertEqual(len(a), 0)

    def test_curriculum_phases(self):
        cfg = OmegaConfig(generations=600)
        s = CurriculumScheduler(cfg)
        self.assertEqual(s.update(0)['phase'], 0)
        self.assertEqual(s.update(200)['allowed_ops'], set(range(1, 16)))
        self.assertEqual(s.update(200)['phase'], 2)

    def test_two_stage_fewer_lbfgs(self):
        base = dict(generations=2, max_layers=1, mcts_simulations=20,
                    rollout_batch=16, max_seq_len=8, embedding_dim=16,
                    alchemist_steps=5, precise_top_k=4)
        _, _, eng_off = run_duffing(two_stage=False, **base)
        _, _, eng_on = run_duffing(two_stage=True, **base)
        off = eng_off.alchemist.lbfgs_calls
        on = eng_on.alchemist.lbfgs_calls
        self.assertGreater(off, 0)
        self.assertGreater(on, 0)
        self.assertLessEqual(on * 5, off, (on, off))

    def test_checkpoint_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "ckpt.json")
            _, _, eng = run_duffing(
                generations=2, max_layers=1, mcts_simulations=4,
                rollout_batch=16, max_seq_len=8, embedding_dim=16,
                checkpoint_enabled=True, checkpoint_every=1,
                checkpoint_path=path)
            self.assertTrue(os.path.exists(path))
            state = Grimoire.load(path)
            self.assertEqual(state['generation'], 2)
            n = 500
            torch.manual_seed(42)
            w1 = (torch.rand(n, dtype=torch.float64) * 4) - 2
            th1 = (torch.rand(n, dtype=torch.float64) * 6) - 3
            th2 = (torch.rand(n, dtype=torch.float64) * 6) - 3
            y = -0.2 * w1 - 1.0 * th1 - 0.5 * th1 ** 3 + 2.5 * torch.cos(th2)
            y = y + 0.05 * torch.randn(n, dtype=torch.float64)
            inputs = torch.stack([w1, th1, th2], dim=1)
            cfg = OmegaConfig(generations=2, max_layers=1,
                              mcts_simulations=4, rollout_batch=16,
                              max_seq_len=8, embedding_dim=16,
                              checkpoint_enabled=True, checkpoint_path=path)
            eng2 = OmegaIndustrial(inputs, y, cfg, torch.device('cpu'))
            eng2.load_checkpoint(path)
            self.assertEqual(eng2.generation, eng.generation)
            for k, v in eng.explorer.state_dict().items():
                self.assertTrue(
                    torch.allclose(v, eng2.explorer.state_dict()[k]), k)
            self.assertEqual(len(eng2.registry.graveyard),
                             len(eng.registry.graveyard))

    def test_benchmarks_import_core(self):
        bench = ROOT / "benchmarks"
        bad_tokens = ('class Op(', 'class OmegaConfig',
                      'class StructureRegistry', 'class IronDome',
                      'from enum import IntEnum')
        for path in sorted(bench.glob('*.py')):
            if path.name == 'common.py':
                continue
            text = path.read_text()
            self.assertIn('from common import cli, make_run', text)
            for bad in bad_tokens:
                self.assertNotIn(bad, text, (path, bad))

    def test_duffing_smoke(self):
        r2, _, _ = run_duffing(
            generations=8, max_layers=2, mcts_simulations=8,
            rollout_batch=16, max_seq_len=10, embedding_dim=16)
        self.assertGreater(r2, 0.5)

    @unittest.skipUnless(os.environ.get("OMEGA_SLOW") == "1", "slow")
    def test_duffing_slow(self):
        r2, _, _ = run_duffing(generations=50, max_layers=4)
        self.assertGreater(r2, 0.99)


if __name__ == "__main__":
    unittest.main()
