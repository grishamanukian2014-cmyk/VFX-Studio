"""Residency planning uses byte counts and has no ML runtime dependency."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from models.vace_skyreels.memory_manager import GIB, MIB, choose_memory_plan


class MemoryPlanningTests(unittest.TestCase):
    def plan(self, **changes):
        values = dict(free_vram_bytes=7*GIB, total_vram_bytes=8*GIB,
            transformer_bytes=35*GIB, vae_bytes=512*MIB, text_encoder_bytes=11*GIB,
            largest_layer_bytes=512*MIB, available_ram_bytes=16*GIB)
        values.update(changes)
        return choose_memory_plan(**values)

    def test_capacity_drives_small_gpu_cache(self):
        plan = self.plan(free_vram_bytes=3500*MIB, total_vram_bytes=4*GIB,
                         activation_reserve_bytes=2*GIB)
        self.assertEqual(plan.mode, 'sequential')
        self.assertTrue(plan.vae_resident)
        self.assertGreater(plan.gpu_cache_bytes, 0)

    def test_large_activation_request_disables_cache(self):
        plan = self.plan(free_vram_bytes=3500*MIB, total_vram_bytes=4*GIB,
                         activation_reserve_bytes=3400*MIB)
        self.assertEqual(plan.gpu_cache_bytes, 0)
        self.assertFalse(plan.vae_resident)
        self.assertFalse(plan.prefetch)

    def test_all_model_residency(self):
        plan = self.plan(free_vram_bytes=70*GIB, total_vram_bytes=80*GIB)
        self.assertEqual(plan.mode, 'none')
        self.assertEqual(plan.gpu_cache_bytes, 0)

    def test_component_residency(self):
        plan = self.plan(free_vram_bytes=48*GIB, total_vram_bytes=48*GIB)
        self.assertEqual(plan.mode, 'model')

    def test_spare_gpu_budget_keeps_reserve(self):
        plan = self.plan()
        resident = 512*MIB if plan.vae_resident else 0
        self.assertLessEqual(plan.gpu_cache_bytes + resident + 512*MIB +
                             plan.activation_reserve_bytes, 7*GIB)

    def test_ram_cache_scales_with_available_memory(self):
        self.assertGreater(self.plan(available_ram_bytes=128*GIB).ram_cache_bytes,
                           self.plan().ram_cache_bytes)
        self.assertEqual(self.plan(available_ram_bytes=2*GIB).ram_cache_bytes, 0)

    def test_worker_limit_bounds_ram_cache(self):
        self.assertLessEqual(self.plan(ram_limit_bytes=8*GIB).ram_cache_bytes, GIB)

    def test_manual_sequential_mode(self):
        plan = self.plan(free_vram_bytes=70*GIB, total_vram_bytes=80*GIB, mode='sequential')
        self.assertEqual(plan.mode, 'sequential')

    def test_unsafe_explicit_residency_rejected(self):
        for mode in ('none', 'model'):
            with self.subTest(mode=mode), self.assertRaises(MemoryError):
                self.plan(mode=mode)

    def test_invalid_counts_rejected(self):
        for values in ({'free_vram_bytes': -1}, {'total_vram_bytes': True},
                       {'activation_reserve_bytes': -1}, {'mode': 'balanced'},
                       {'free_vram_bytes': 9*GIB}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                self.plan(**values)


if __name__ == '__main__': unittest.main()
