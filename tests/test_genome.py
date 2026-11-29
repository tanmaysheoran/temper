import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import FrozenInstanceError
from pathlib import Path
from tempfile import TemporaryDirectory

from temper import GenomeError, validate_genome
from temper.__main__ import main
from tests import DEFAULT_GENOME


class GenomeTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(DEFAULT_GENOME.read_text())

    def assert_invalid(self, path):
        with self.assertRaises(GenomeError) as caught:
            validate_genome(self.data)
        self.assertIn(path, str(caught.exception))

    def test_default_loads_into_deeply_read_only_rules(self):
        genome = validate_genome(self.data)
        self.assertEqual(len(genome.neuron_types), 6)
        with self.assertRaises(TypeError):
            genome.connections["x", "y"] = None
        with self.assertRaises(FrozenInstanceError):
            genome.neuron_types["sensory_relay"].max_out = 1
        self.data["neuron_types"]["sensory_relay"]["accepts"].clear()
        self.assertEqual(genome.neuron_types["sensory_relay"].accepts, ("encoded_input",))

    def test_unknown_endpoint_identifies_rule_and_field(self):
        for field in ("source", "target"):
            with self.subTest(field=field):
                rule = self.data["connections"][1]
                saved = rule[field]
                rule[field] = "missing_type"
                self.assert_invalid(f"$.connections[1].{field}")
                rule[field] = saved

    def test_conflicting_pair(self):
        rule = self.data["connections"][0]
        self.data["connections"].append(dict(rule, grow=True))
        self.assert_invalid("$.connections[10]")

    def test_rule_contradicts_registry_effect(self):
        self.data["connections"][0]["effect"] = "inhibition"
        self.assert_invalid("$.connections[0].effect")

    def test_allow_self_requires_same_type(self):
        self.data["connections"][0]["allow_self"] = True
        self.assert_invalid("$.connections[0].allow_self")

    def test_unreachable_rule(self):
        self.data["connections"][0]["initialize"] = False
        self.assert_invalid("$.connections[0]")

    def test_invalid_values_and_bounds_identify_memory_field(self):
        samples = (
            ("trace", "bounds", [1, 0], "bounds"),
            ("trace", "bounds", [0], "bounds"),
            ("weight", "bounds", [0, float("inf")], "bounds[1]"),
            ("weight", "bounds", [-1, 1], "bounds[0]"),
            ("weight", "initial", 1.1, "initial"),
            ("trace", "initial", float("nan"), "initial"),
            ("trace", "decay_time", 0, "decay_time"),
            ("trace", "decay_unit", "ticks", "decay_unit"),
            ("weight", "gain", -1, "gain"),
        )
        for section, key, value, offending in samples:
            with self.subTest(section=section, key=key, value=value):
                fields = self.data["memory_policies"]["association_memory"][section]
                saved = fields[key]
                fields[key] = value
                self.assert_invalid(f"$.memory_policies.association_memory.{section}.{offending}")
                fields[key] = saved

    def test_required_gate_must_exist_and_cannot_itself_be_a_blocker(self):
        policy = self.data["memory_policies"]["association_memory"]["weight"]
        policy["gate"] = "unknown_gate"
        self.assert_invalid(".weight.gate")
        policy["gate"] = "consolidation"
        policy["block_on"] = ["consolidation"]
        self.assert_invalid(".weight.block_on")

    def test_capacity_and_permissions_are_strictly_typed(self):
        neuron = self.data["neuron_types"]["sensory_relay"]
        neuron["max_out"] = True
        self.assert_invalid("$.neuron_types.sensory_relay.max_out")
        neuron["max_out"] = 8
        self.data["connections"][0]["grow"] = "false"
        self.assert_invalid("$.connections[0].grow")

    def test_misspelled_field_is_an_error(self):
        self.data["connections"][0]["prunne"] = True
        self.assert_invalid("$.connections[0].prunne")

    def test_inspection_reflects_edited_registry_and_table(self):
        self.data["neuron_types"]["sensory_relay"]["role"] = "Example edited role"
        self.data["connections"].pop()
        with TemporaryDirectory() as folder:
            path = Path(folder) / "edited.json"
            path.write_text(json.dumps(self.data))
            output = io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(main(["inspect", str(path)]), 0)
        registry, wiring = output.getvalue().split("Allowed directed connections")
        self.assertIn("Example edited role", registry)
        self.assertEqual(len(wiring.strip().splitlines()) - 1, 9)
        self.assertFalse(any(row.startswith("neuromodulatory_neuron") for row in wiring.splitlines()))

    def test_cli_rejects_duplicate_json_field_with_location(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "invalid.json"
            path.write_text('{"connections":[{"grow":true,"grow":false}]}')
            errors = io.StringIO()
            with redirect_stderr(errors):
                self.assertNotEqual(main(["validate", str(path)]), 0)
            self.assertIn("$.connections[0].grow", errors.getvalue())
