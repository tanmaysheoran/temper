import math
import unittest

from temper import load_genome
from temper.memory import SynapticMemory, consolidate, decay_trace, record_trace
from tests import DEFAULT_GENOME


class TransitionTests(unittest.TestCase):
    def setUp(self):
        self.policy = load_genome(DEFAULT_GENOME).memory_policies["association_memory"]
        self.initial = SynapticMemory.initial(self.policy)

    def test_trace_requires_coactivity_and_obeys_cap(self):
        for pre, post in ((False, True), (True, False), (False, False)):
            self.assertEqual(record_trace(self.policy, self.initial, pre_active=pre, post_active=post),
                             self.initial)
        marked = record_trace(self.policy, self.initial, pre_active=True, post_active=True)
        self.assertEqual(marked, SynapticMemory(0.25, 0.5))
        nearly_full = SynapticMemory(0.99, 0.5)
        self.assertEqual(record_trace(self.policy, nearly_full, pre_active=True, post_active=True).trace, 1)

    def test_explicit_decay_over_one_time_constant_only_changes_trace(self):
        old = SynapticMemory(1, 0.7)
        self.assertEqual(decay_trace(self.policy, old, 0), old)
        new = decay_trace(self.policy, old, 5)
        self.assertAlmostEqual(new.trace, 1 / math.e)
        self.assertEqual(new.weight, old.weight)
        self.assertEqual(old.trace, 1)

    def test_elapsed_time_must_be_finite_and_nonnegative(self):
        for invalid in (-1, True, float("nan"), float("inf")):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                decay_trace(self.policy, self.initial, invalid)

    def test_consolidation_requires_both_gate_and_positive_trace(self):
        old = SynapticMemory(0.5, 0.7)
        gate = ("consolidation",)
        self.assertEqual(consolidate(self.policy, old, ()), old)
        self.assertEqual(consolidate(self.policy, self.initial, gate), self.initial)
        updated = consolidate(self.policy, old, gate)
        self.assertAlmostEqual(updated.weight, 0.75)
        self.assertEqual(updated.trace, old.trace)

    def test_consolidation_saturates_at_upper_bound(self):
        old = SynapticMemory(1, 0.99)
        self.assertEqual(consolidate(self.policy, old, ("consolidation",)).weight, 1)
