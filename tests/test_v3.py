import copy
import json
import random
import tempfile
import unittest
from pathlib import Path

from temper import validate_genome
from temper.v3.brain import ASSOC, GATE, INPUTS, Brain, founder, mutate, new_rule
from temper.v3.evolution import connect, evaluate, init_worker, initialize, load, training_step
from temper.v3.room import Case, MODES, Room, SENSES, cases, reference_action
from temper.v3.run import read
from temper.v3.trials import INTERVENTIONS, layers, lifetime, metrics, objectives, totals

ROOT = Path(__file__).resolve().parents[1]
CONFIG = read(ROOT / "configs/v3.json")
RAW = read(ROOT / "genomes/default.json")
GENOME = validate_genome(RAW)


def tiny_genes(threshold=0.45):
    return {"nodes": {"a": ASSOC, "b": ASSOC, "g": GATE},
            "edges": [("in0", "a"), ("a", "b"), ("a", "out1"), ("a", "g"), ("g", "a")],
            "rule": new_rule(random.Random(1)), "cooldown": 0, "threshold": threshold}


class RoomTests(unittest.TestCase):
    def room(self, stage=1, mode="fixed"):
        return Room(CONFIG["room"], Case(stage, mode, 19), 48)

    def test_lethal_boundaries_and_terminal_action(self):
        for temp, cause in ((10, "lethal_cold"), (42, "lethal_heat")):
            r = self.room()
            r.temp = temp
            r.expose()
            self.assertEqual((r.health, r.death), (0, cause))
            with self.assertRaises(ValueError):
                r.step(None)

    def test_safe_boundary_damage_recovery_and_exhaustion(self):
        r = self.room()
        for temp in (18, 32):
            r.temp = temp
            r.expose()
            self.assertEqual(r.health, 1)
        r.temp = 36
        r.expose()
        self.assertTrue(r.distress)
        self.assertGreater(r.impairment, 0)
        health = r.health
        r.temp = 24
        r.expose()
        self.assertTrue(r.relief)
        self.assertGreater(r.health, health)
        r.temp = 15
        while not r.done:
            r.expose()
        self.assertEqual(r.death, "cumulative_injury")

    def test_mapping_and_pending_command_survive_remap(self):
        r = self.room(2, "remap")
        original = r.mapping.copy()
        r.tick = r.horizon // 2 - 1
        r.delay = 2
        r.devices["heater"] = True
        r.step(original.index("light"))
        self.assertTrue(r.devices["heater"])
        self.assertFalse(r.devices["light"])
        self.assertTrue(all(a != b for a, b in zip(original, r.mapping)))
        r.step(None)
        r.step(None)
        self.assertTrue(r.devices["light"])
        self.assertTrue(r.observe()[SENSES.index("light")])
        for mode in ("fixed", "shuffled"):
            r = self.room(mode=mode)
            mapping = r.mapping.copy()
            while not r.done:
                r.step(None)
            self.assertEqual(r.mapping, mapping)

    def test_blind_interface_and_reference_feasibility(self):
        for case in cases(CONFIG["seed"], "preflight", 0, (1, 2, 3), 1):
            r = Room(CONFIG["room"], case, 96)
            self.assertEqual(len(r.observe()), len(INPUTS))
            self.assertTrue(all(type(v) is bool for v in r.observe()))
            count = 0
            while not r.done:
                r.step(reference_action(r))
                count += 23 <= r.temp <= 25
            self.assertIsNone(r.death)
            self.assertGreater(count, 24)

    def test_panel_reproducibility_and_distinct_splits(self):
        r = self.room(3, "shuffled")
        other = self.room(3, "shuffled")
        self.assertEqual(r.mapping, other.mapping)
        for a in (0, None, 1):
            r.step(a)
            other.step(a)
        self.assertEqual(r.temp, other.temp)
        pools = [set(c.seed for c in cases(11, split, 0, [1, 2, 3], 3))
                 for split in ("selection", "validation", "locked")]
        self.assertEqual(len(set.union(*pools)), sum(map(len, pools)))

    def test_energy_for_powered_devices(self):
        r = self.room(3)
        r.devices.update(power=False, ac=True, vent=True)
        r.step(None)
        self.assertEqual(r.energy, 0)
        r.devices["power"] = True
        r.step(None)
        self.assertEqual(r.energy, CONFIG["room"]["device_energy"]["ac"])


class BrainTests(unittest.TestCase):
    def brain(self, condition="intact", threshold=0.45):
        return Brain(GENOME, tiny_genes(threshold), CONFIG["brain"], 5, condition)

    def test_ports_cause_motor_and_injury_can_silence_it(self):
        inputs = (True,) + (False,) * (len(INPUTS) - 1)
        self.assertIsNone(self.brain().act(tuple(False for _ in INPUTS), 0, 3, 0))
        self.assertEqual(self.brain().act(inputs, 0, 3, 0), 1)
        self.assertIsNone(self.brain().act(inputs, 1, 3, 0))

    def test_existing_fast_trace_changes_transmission_and_decays(self):
        for condition, active in (("intact", True), ("no_fast_drive", False)):
            b = self.brain(condition, threshold=0.7)
            for _ in range(4):
                b.net.record_trace("in0", "a", pre_active=True, post_active=True)
            b.net.set_input("in0", False)
            b.pulse(0)
            self.assertLess(b.net.memory.synapses["in0", "a"].trace, 1)
            b.net.set_input("in0", True)
            b.pulse(0)
            self.assertEqual(b.net.neurons["a"].firing, active)

    def test_consolidation_requires_delivered_gate(self):
        for condition, enabled, expect_change in (("intact", False, False), ("intact", True, True),
                                                    ("no_consolidation", True, False), ("no_short_term", True, False)):
            b = self.brain(condition)
            b.net.set_input("in0", True)
            b.net.set_firing("g", enabled)
            b.pulse(0)
            self.assertEqual(b.net.weight("in0", "a") > 0.5, expect_change)

    def test_growth_and_retirement_are_atomic(self):
        b = self.brain()
        net = b.net
        before = (dict(net.neurons), dict(net.connections), dict(net.memory.synapses))
        self.assertFalse(net.grow_neuron("x", ASSOC, [("a", "x"), ("x", "out1")]))
        self.assertFalse(net.retire_neuron("a"))
        self.assertEqual(before, (dict(net.neurons), dict(net.connections), dict(net.memory.synapses)))
        self.assertTrue(net.grow_neuron("x", ASSOC, [("a", "x"), ("x", "b")]))
        self.assertTrue(net.retire_neuron("x"))
        self.assertEqual(before, (dict(net.neurons), dict(net.connections), dict(net.memory.synapses)))

    def test_edits_cost_and_newborn_isolation(self):
        b = self.brain()
        b.rule.update(growth=1, neuron_chance=1)
        b.rewire(False)
        self.assertEqual(b.counts["edits"], 3)
        self.assertEqual(b.net.neurons["new0"].type_id, ASSOC)
        b.rule.update(growth=0, distress_bias=0)
        b.rewire(False)
        self.assertEqual(b.edit_counts["retire_neuron"], 1)
        fresh = self.brain()
        self.assertEqual(fresh.counts["edits"], 0)
        self.assertEqual(fresh.net.weight("in0", "a"), 0.5)
        self.assertEqual(fresh.net.memory.synapses["in0", "a"].trace, 0)

    def test_live_exchange_preserves_acquired_state(self):
        b = self.brain()
        b.net.record_trace("in0", "a", pre_active=True, post_active=True)
        before = dict(b.net.memory.synapses)
        donor = {"id": "training", "rule": new_rule(random.Random(15))}
        self.assertTrue(b.receive(donor))
        self.assertEqual(b.rule, donor["rule"])
        self.assertEqual(b.net.memory.synapses, before)
        self.assertFalse(self.brain("no_sharing").receive(donor))
        self.assertNotEqual(b.genes["rule"], b.rule)

    def test_lifetime_edits_intervention_and_accounting(self):
        genes = founder(GENOME, random.Random(3))
        genes["rule"].update(interval=1, growth=1, neuron_chance=1)
        p = {"genes": genes, "donor": {"id": "teacher", "rule": genes["rule"]}}
        for intervention in INTERVENTIONS:
            r = lifetime(GENOME, CONFIG, Case(1, "fixed", 23), p, intervention)
            self.assertEqual(r["neural_cost"], sum(v*CONFIG["brain"]["cost"][k] for k,v in r["resources"].items()))
            self.assertEqual(r["transfer"], intervention != "no_sharing" and r["ticks"] > CONFIG["ticks"]//2)
            self.assertEqual(bool(r["edits"]), intervention != "no_rewiring")

    def test_mutation_preserves_parent_and_yields_valid_circuits(self):
        rng = random.Random(8)
        parent = founder(GENOME, rng)
        original = copy.deepcopy(parent)
        child = parent
        for _ in range(60):
            child = mutate(GENOME, child, rng, 20)
            Brain(GENOME, child, CONFIG["brain"], 1)
        self.assertEqual(parent, original)
        self.assertNotEqual(child, parent)


class EvolutionTests(unittest.TestCase):
    def test_pareto_retains_distinct_cost_tradeoffs(self):
        def candidate(name, neural, energy, survival=1):
            return {"id": name, "score": dict(survival=survival, comfort=0.4, neural=neural, energy=energy)}
        front = next(layers([candidate("small", 1, 10), candidate("cool", 10, 1),
                             candidate("wasteful", 10, 11), candidate("dies", 0, 0, 0.5)]))
        self.assertEqual({p["id"] for p in front}, {"small", "cool"})
        self.assertEqual(objectives(candidate("dies", 0, 0, 0.5)["score"])[2:], (0, 0))

    def test_dead_trials_never_count_as_cheap_survivors(self):
        base = dict(comfort=0.1, excursion=2, ticks=10, transfer=False, presses=1,
                    resources={}, post_exchange_edits={})
        rows = [dict(base, survived=0, death="lethal_heat", neural_cost=0, energy=0),
                dict(base, survived=1, death=None, neural_cost=200, energy=10)]
        score = metrics(totals(rows))
        self.assertEqual((score["survival"], score["neural"], score["energy"]), (0.5, 200, 10))
        self.assertEqual(objectives(score)[2:], (0, 0))

    def test_generation_restarts_bit_for_bit(self):
        cfg = dict(CONFIG, ticks=48, population=4, archive_size=2, validation_every=3, selection_repeats=1)
        init_worker(cfg, RAW)
        def batch(tasks):
            return list(map(evaluate, tasks))
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "trial"
            initialize(path, cfg, RAW)
            db = connect(path)
            try:
                state = load(db)
                training_step(db, state, cfg, GENOME, batch)
                checkpoint = json.loads(json.dumps(state))
                training_step(db, state, cfg, GENOME, batch)
                expected = state
                with db:
                    db.execute("DELETE FROM generations WHERE generation=1")
                    db.execute("DELETE FROM lineages WHERE generation=1")
                training_step(db, checkpoint, cfg, GENOME, batch)
                for key in ("population", "archive", "stage", "promotions", "generation"):
                    self.assertEqual(checkpoint[key], expected[key])
                row = db.execute("SELECT summary FROM generations WHERE generation=1").fetchone()
                self.assertGreater(json.loads(row[0])["transfer_events"], 0)
            finally:
                db.close()
