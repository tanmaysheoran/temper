"""Inherited circuits and lifetime-only neural state for the room experiment."""

import copy
import random
from collections import Counter, defaultdict

from temper import NetworkState
from .room import DEVICES, SENSES, seed_for

ASSOC = "excitatory_association"
INHIB = "inhibitory_interneuron"
DISINHIB = "disinhibitory_interneuron"
GATE = "neuromodulatory_neuron"
HIDDEN = (ASSOC, INHIB, DISINHIB, GATE)
INPUTS = tuple(f"in{i}" for i in range(len(SENSES)))
OUTPUTS = tuple(f"out{i}" for i in range(len(DEVICES)))


def new_rule(rng):
    return {"interval": rng.randint(3, 12), "distress_bias": rng.uniform(0, 0.5),
            "growth": rng.uniform(0.15, 0.7), "neuron_chance": rng.uniform(0.1, 0.6),
            "weak_trace": rng.uniform(0.05, 0.4)}


def circuit(genome, genes):
    net = NetworkState(genome)
    for name in INPUTS:
        net.add_neuron(name, "sensory_relay")
    for name in OUTPUTS:
        net.add_neuron(name, "output_projection")
    for name, kind in genes["nodes"].items():
        net.add_neuron(name, kind)
    for source, target in genes["edges"]:
        decision = net.add_connection(source, target, "initialize")
        if not decision:
            raise ValueError(f"invalid inherited edge {source}->{target}: {decision.reason}")
    return net


def founder(genome, rng):
    size = rng.randint(5, 10)
    nodes = {f"a{i}": ASSOC for i in range(size)}
    nodes.update(i=INHIB, d=DISINHIB, g=GATE)
    genes = {"nodes": nodes, "edges": [], "threshold": rng.uniform(0.36, 0.84),
             "cooldown": rng.randint(1, 6), "rule": new_rule(rng)}
    net = circuit(genome, genes)
    assoc = list(nodes)[:size]

    def link(source, target):
        net.add_connection(source, target, "initialize")

    for index, a in enumerate(assoc):
        for sensor in rng.sample(INPUTS, rng.randint(2, 6)):
            link(sensor, a)
        link(a, OUTPUTS[index % len(OUTPUTS)])
        link(a, rng.choice(assoc))
    for target in ("i", "d", "g"):
        link(rng.choice(assoc), target)
    link("d", "i")
    link("i", rng.choice((*assoc, *OUTPUTS)))
    for target in rng.sample(assoc, min(3, size)):
        link("g", target)
    genes["edges"] = list(net.connections)
    return genes


def mutate(genome, parent, rng, max_assoc):
    child = copy.deepcopy(parent)
    nodes = child["nodes"]
    for _ in range(rng.randint(1, 4)):
        op = rng.choice(("node", "edge", "edge", "drop", "rule", "threshold", "cooldown"))
        if op == "node":
            if len(nodes) > 4 and rng.random() < 0.45:
                name = rng.choice(list(nodes))
                if nodes[name] == ASSOC and list(nodes.values()).count(ASSOC) <= 2:
                    continue
                del nodes[name]
                child["edges"] = [e for e in child["edges"] if name not in e]
            elif len(nodes) < max_assoc + 6:
                kind = rng.choice((ASSOC, ASSOC, *HIDDEN))
                if kind == ASSOC and list(nodes.values()).count(ASSOC) >= max_assoc:
                    continue
                name = next(f"h{i}" for i in range(len(nodes)+1) if f"h{i}" not in nodes)
                nodes[name] = kind
                net = circuit(genome, child)
                endpoints = list(net.neurons)
                rng.shuffle(endpoints)
                for source, target in ((name, None), (None, name)):
                    for other in endpoints:
                        if net.add_connection(source or other, target or other, "initialize"):
                            break
                child["edges"] = list(net.connections)
        elif op == "edge":
            net = circuit(genome, child)
            for _ in range(40):
                edge = rng.sample(list(net.neurons), 2)
                if net.add_connection(*edge, "initialize"):
                    child["edges"].append(edge)
                    break
        elif op == "drop" and child["edges"]:
            child["edges"].pop(rng.randrange(len(child["edges"])))
        elif op == "rule":
            rule = new_rule(rng)
            key = rng.choice(list(rule))
            child["rule"][key] = rule[key]
        elif op == "threshold":
            child["threshold"] = min(1.5, max(0.15, child["threshold"] + rng.gauss(0, 0.15)))
        elif op == "cooldown":
            child["cooldown"] = min(10, max(0, child["cooldown"] + rng.choice((-1, 1))))
    return child


class Brain:
    def __init__(self, genome, genes, settings, seed, intervention="intact"):
        self.net = circuit(genome, genes)
        self.settings, self.genes = settings, genes
        self.rule = dict(genes["rule"])
        self.intervention = intervention
        self.rewiring_enabled = intervention != "no_rewiring" and not settings.get("fixed_wiring", False)
        self.edit_rng = random.Random(seed_for(seed, "edit"))
        self.motor_rng = random.Random(seed_for(seed, "motor"))
        self.injury_rng = random.Random(seed_for(seed, "injury"))
        self.activity = Counter()
        self.counts = Counter()
        self.edit_counts = Counter()
        self.edit_log = []
        self.born, self.wait = 0, 0

    def receive(self, donor):
        if donor is not None and self.intervention != "no_sharing":
            self.rule = dict(donor["rule"])
            return True
        return False

    def rewire(self, distress):
        net, rule, rng = self.net, self.rule, self.edit_rng
        assoc = [name for name, neuron in net.neurons.items() if neuron.type_id == ASSOC]
        if len(assoc) < 2:
            return
        # Local activity biases endpoint selection; equal activity gets a seeded tie break.
        rng.shuffle(assoc)
        hot = max(assoc, key=self.activity.__getitem__)
        grow = rng.random() < rule["growth"] + rule["distress_bias"] * distress
        change_node = rng.random() < rule["neuron_chance"]
        if grow and change_node and len(assoc) < self.settings["max_associations"]:
            target = next(n for n in reversed(assoc) if n != hot)
            new = f"new{self.born}"
            if net.grow_neuron(new, ASSOC, ((hot, new), (new, target))):
                self.born += 1
                self.log_edit("grow_neuron", [hot, new, target], 3)
        elif grow:
            for target in assoc:
                if net.add_connection(hot, target, "grow"):
                    self.log_edit("grow_edge", [hot, target], 1)
                    break
        elif change_node and len(assoc) > 2:
            for cold in sorted(assoc, key=self.activity.__getitem__):
                incident = sum(cold in e for e in net.connections)
                if net.retire_neuron(cold):
                    self.activity.pop(cold, None)
                    self.log_edit("retire_neuron", [cold], 1 + incident)
                    break
        else:
            edges = [(m.trace, edge) for edge, m in net.memory.synapses.items()
                     if edge[0] in assoc and m.trace <= rule["weak_trace"] and net.can_prune(*edge)]
            if edges:
                _, edge = min(edges)
                net.prune_connection(*edge)
                self.log_edit("prune_edge", list(edge), 1)

    def log_edit(self, kind, endpoints, units):
        self.edit_counts[kind] += 1
        self.counts["edits"] += units
        self.edit_log.append((kind, endpoints))

    def pulse(self, impairment):
        net = self.net
        nodes, edges, memories = net.neurons, net.connections, net.memory.synapses
        active = {name for name, neuron in nodes.items() if neuron.firing}
        events = defaultdict(list)
        excitation = Counter()
        fast_gain = 0 if self.intervention in ("no_short_term", "no_fast_drive") else self.settings["trace_drive"]
        for edge, link in edges.items():
            source, target = edge
            if source in active:
                events[target].append(edge)
                if link.effect == "excitation":
                    memory = memories.get(edge)
                    excitation[target] += (memory.weight + fast_gain * memory.trace
                                           if memory is not None else net.genome.fixed_weight)
        fired = set()
        for name, neuron in nodes.items():
            if name in INPUTS:
                if neuron.firing:
                    fired.add(name)
                continue
            requested = excitation[name] >= self.genes["threshold"]
            if requested and impairment and self.injury_rng.random() < impairment:
                requested = False
            if net.set_firing(name, requested, deliveries=events[name]):
                fired.add(name)
            self.activity[name] = 0.85 * self.activity[name] + 0.15 * (name in fired)
        for edge, memory in memories.items():
            if self.intervention == "no_short_term":
                continue
            source, target = edge
            if memory.trace:
                net.decay_trace(*edge, 1 / self.settings["substeps"])
            if source in active and target in fired:
                net.record_trace(*edge, pre_active=True, post_active=True, deliveries=events[target])
            if events[target] and self.intervention != "no_consolidation" and memories[edge].trace:
                net.consolidate(*edge, deliveries=events[target])
        self.counts["spikes"] += len(fired)
        self.counts["deliveries"] += sum(map(len, events.values()))
        return [i for i, name in enumerate(OUTPUTS) if net.read_output(name)]

    def act(self, observation, impairment, buttons, tick):
        self.edit_log.clear()
        for name, value in zip(INPUTS, observation, strict=True):
            self.net.set_input(name, value)
        votes = Counter()
        for _ in range(self.settings["substeps"]):
            votes.update(self.pulse(impairment))
        self.counts["neuron_ticks"] += len(self.net.neurons)
        self.counts["edge_ticks"] += len(self.net.connections)
        if self.rewiring_enabled and (tick + 1) % self.rule["interval"] == 0:
            self.rewire(observation[SENSES.index("distress")])
        if self.wait:
            self.wait -= 1
            return None
        peak = max((votes[i] for i in range(buttons)), default=0)
        if peak:
            self.wait = self.genes["cooldown"]
            return self.motor_rng.choice([i for i in range(buttons) if votes[i] == peak])
        return None
