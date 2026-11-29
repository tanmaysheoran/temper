import json
import unittest

from temper import Decision, NetworkState, load_genome, validate_genome
from temper.memory import SynapticMemory
from tests import DEFAULT_GENOME


def populate(genome):
    net = NetworkState(genome)
    for node, kind in (
        ("s", "sensory_relay"), ("a", "excitatory_association"), ("b", "excitatory_association"),
        ("i", "inhibitory_interneuron"), ("d", "disinhibitory_interneuron"),
        ("m", "neuromodulatory_neuron"), ("o", "output_projection"),
    ):
        net.add_neuron(node, kind)
    return net


def snapshot(net):
    return dict(net.neurons), dict(net.connections), dict(net.memory.synapses)


class WiringTests(unittest.TestCase):
    def setUp(self):
        self.net = populate(load_genome(DEFAULT_GENOME))

    def wire(self, source, target, phase="initialize"):
        query = self.net.can_connect(source, target, phase)
        self.assertEqual(query, Decision(True, "allowed"))
        self.assertEqual(self.net.add_connection(source, target, phase), query)

    def assert_rejected(self, source, target, phase, reason):
        before = snapshot(self.net)
        query = self.net.can_connect(source, target, phase)
        self.assertEqual(query, Decision(False, reason))
        self.assertFalse(query)
        self.assertEqual(self.net.add_connection(source, target, phase), query)
        self.assertEqual(snapshot(self.net), before)

    def test_permitted_edge_receives_fresh_memory(self):
        self.wire("s", "a")
        self.assertEqual(self.net.connections["s", "a"].effect, "excitation")
        self.assertEqual(self.net.memory.synapses["s", "a"], SynapticMemory(0, 0.5))

    def test_unknowns_and_unlisted_pair(self):
        self.assert_rejected("s", "o", "initialize", "forbidden_pair")
        self.assert_rejected("x", "a", "initialize", "unknown_source")
        self.assert_rejected("s", "x", "grow", "unknown_target")
        self.assert_rejected("s", "a", "other", "unknown_phase")

    def test_distinct_neurons_can_form_reciprocal_edges(self):
        self.wire("a", "b", "grow")
        self.wire("b", "a", "grow")
        self.assert_rejected("a", "a", "grow", "self_connection_forbidden")
        self.assert_rejected("a", "b", "grow", "duplicate_connection")

    def test_duplicate_preserves_existing_memory(self):
        self.wire("s", "a")
        self.net.record_trace("s", "a", pre_active=True, post_active=True)
        self.assert_rejected("s", "a", "initialize", "duplicate_connection")

    def test_both_endpoint_capacity_limits_apply_across_rule_types(self):
        data = json.loads(DEFAULT_GENOME.read_text())
        data["neuron_types"]["sensory_relay"]["max_out"] = 1
        data["neuron_types"]["excitatory_association"]["max_in"] = 1
        self.net = populate(validate_genome(data))
        self.wire("s", "a")
        self.assert_rejected("s", "b", "initialize", "source_at_capacity")
        self.assert_rejected("m", "a", "initialize", "target_at_capacity")

    def test_growth_and_pruning_restrictions(self):
        self.assert_rejected("s", "a", "grow", "growth_forbidden")
        self.wire("s", "a")
        before = snapshot(self.net)
        self.assertEqual(self.net.prune_connection("s", "a"), Decision(False, "pruning_forbidden"))
        self.assertEqual(self.net.prune_connection("a", "b"), Decision(False, "missing_connection"))
        self.assertEqual(snapshot(self.net), before)

    def test_pruning_releases_capacity_and_discards_only_that_edges_memory(self):
        data = json.loads(DEFAULT_GENOME.read_text())
        data["neuron_types"]["excitatory_association"]["max_in"] = 1
        self.net = populate(validate_genome(data))
        self.wire("a", "b", "grow")
        self.wire("b", "a", "grow")
        self.net.record_trace("a", "b", pre_active=True, post_active=True)
        self.assert_rejected("s", "b", "initialize", "target_at_capacity")
        self.assertTrue(self.net.prune_connection("a", "b").allowed)
        self.assertNotIn(("a", "b"), self.net.connections)
        self.assertNotIn(("a", "b"), self.net.memory.synapses)
        self.assertIn(("b", "a"), self.net.memory.synapses)
        self.wire("a", "b", "grow")
        self.assertEqual(self.net.memory.synapses["a", "b"].trace, 0)

    def test_edited_rule_can_allow_self_and_be_growth_only(self):
        data = json.loads(DEFAULT_GENOME.read_text())
        rule = next(row for row in data["connections"] if row["source"] == row["target"])
        rule.update(initialize=False, allow_self=True)
        self.net = populate(validate_genome(data))
        self.assert_rejected("a", "a", "initialize", "initialization_forbidden")
        self.wire("a", "a", "grow")

    def test_disinhibitory_output_is_inhibitory_and_target_restricted(self):
        self.wire("d", "i")
        self.assertEqual(self.net.connections["d", "i"].effect, "inhibition")
        self.assertFalse(self.net.set_firing("i", True, deliveries=[("d", "i")]))
        self.assert_rejected("d", "a", "initialize", "forbidden_pair")

    def test_external_ports(self):
        self.net.set_input("s", True)
        self.assertTrue(self.net.neurons["s"].firing)
        self.assertFalse(self.net.read_output("o"))
        self.net.set_firing("o", True)
        self.assertTrue(self.net.read_output("o"))
        with self.assertRaises(ValueError):
            self.net.set_input("o", False)
        with self.assertRaises(ValueError):
            self.net.read_output("s")
        self.assertTrue(self.net.read_output("o"))

    def test_inhibited_target_can_consolidate_an_existing_trace(self):
        for source in ("s", "i", "m"):
            self.wire(source, "a")
        marked = self.net.record_trace("s", "a", pre_active=True, post_active=True)
        inhibited = [("i", "a")]
        self.assertFalse(self.net.set_firing("a", True, deliveries=inhibited))
        self.assertEqual(self.net.record_trace("s", "a", pre_active=True, post_active=True,
                                              deliveries=inhibited), marked)
        decayed = self.net.decay_trace("s", "a", 5)
        self.assertLess(decayed.trace, marked.trace)
        self.assertEqual(self.net.consolidate("s", "a", deliveries=inhibited), decayed)
        updated = self.net.consolidate("s", "a", deliveries=[*inhibited, ("m", "a")])
        self.assertAlmostEqual(updated.weight, decayed.weight + 0.1 * decayed.trace)
        self.assertFalse(self.net.neurons["a"].firing)

    def test_gate_delivery_is_local_even_when_its_source_connects_to_both_targets(self):
        for source, target in (("s", "a"), ("m", "a"), ("m", "b")):
            self.wire(source, target)
        marked = self.net.record_trace("s", "a", pre_active=True, post_active=True)
        self.assertEqual(self.net.consolidate("s", "a", deliveries=[("m", "b")]), marked)
        self.assertGreater(self.net.consolidate("s", "a", deliveries=[("m", "a")]).weight, marked.weight)
        weight = self.net.weight("s", "a")
        self.assertEqual(self.net.consolidate("s", "a").weight, weight)

    def test_fabricated_gate_delivery_fails_before_mutation(self):
        self.wire("s", "a")
        self.net.record_trace("s", "a", pre_active=True, post_active=True)
        before = snapshot(self.net)
        with self.assertRaises(KeyError):
            self.net.consolidate("s", "a", deliveries=[("m", "a")])
        self.assertEqual(snapshot(self.net), before)

    def test_edited_blocking_policies_are_independent(self):
        data = json.loads(DEFAULT_GENOME.read_text())
        policy = data["memory_policies"]["association_memory"]
        policy["trace"]["block_on"] = []
        policy["weight"]["block_on"] = ["inhibition"]
        self.net = populate(validate_genome(data))
        for source in ("s", "m", "i"):
            self.wire(source, "a")
        deliveries = [("m", "a"), ("i", "a")]
        self.assertFalse(self.net.set_firing("a", True, deliveries=deliveries))
        marked = self.net.record_trace("s", "a", pre_active=True, post_active=True, deliveries=deliveries)
        self.assertGreater(marked.trace, 0)
        self.assertEqual(self.net.consolidate("s", "a", deliveries=deliveries), marked)

    def test_output_readout_has_fixed_weight_and_no_memory(self):
        self.wire("a", "o")
        self.wire("m", "a")
        self.assertIsNone(self.net.record_trace("a", "o", pre_active=True, post_active=True))
        self.assertIsNone(self.net.consolidate("a", "o", deliveries=[("m", "a")]))
        self.assertNotIn(("a", "o"), self.net.memory.synapses)
        self.assertEqual(self.net.weight("a", "o"), self.net.genome.fixed_weight)

    def test_two_networks_from_one_genome_have_independent_state(self):
        other = populate(self.net.genome)
        for net in (self.net, other):
            net.add_connection("s", "a", "initialize")
            net.add_connection("m", "a", "initialize")
        before = snapshot(other)
        self.wire("a", "b", "grow")
        self.net.set_firing("a", True)
        self.net.record_trace("s", "a", pre_active=True, post_active=True)
        self.net.consolidate("s", "a", deliveries=[("m", "a")])
        self.assertEqual(snapshot(other), before)
        self.assertEqual(other.weight("s", "a"), 0.5)
        self.assertGreater(self.net.weight("s", "a"), other.weight("s", "a"))
