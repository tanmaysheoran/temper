"""A seeded thermal environment. The controller receives only encoded port values."""

import hashlib
import math
import random
from dataclasses import dataclass

MODES = ("fixed", "shuffled", "remap")
DEVICES = ("ac", "heater", "light", "power", "vent")
SENSES = ("cold", "comfortable", "hot", "warming", "cooling", "distress",
          "relief", "airflow", "light", "power", *(f"click{i}" for i in range(5)))


def seed_for(*parts: object) -> int:
    import json
    data = json.dumps(parts, separators=(",", ":")).encode()
    return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "big")


@dataclass(frozen=True)
class Case:
    stage: int
    mode: str
    seed: int


def cases(seed, split, batch, stages, repeats):
    return [Case(stage, mode, seed_for(seed, split, batch, stage, mode, rep))
            for stage in stages for mode in MODES for rep in range(repeats)]


class Room:
    def __init__(self, config, case, horizon):
        if case.stage not in (1, 2, 3, 4) or case.mode not in MODES or (horizon is not None and horizon < 2):
            raise ValueError("invalid room stage, mode or horizon")
        self.remap_tick = 48 if horizon is None else horizon // 2
        self.cfg, self.case, self.horizon = config, case, horizon
        rng = random.Random(seed_for(case.seed, "weather"))
        self.warm = rng.choice((-1, 1))
        self.temp = 24 + self.warm * rng.uniform(2, 5)
        self.ambient = 24 + self.warm * rng.uniform(9, 13)
        self.phase = rng.uniform(0, 2 * math.pi)
        self.velocity = 0.0
        self.health, self.distress, self.relief = 1.0, False, False
        self.tick, self.energy, self.death = 0, 0.0, None
        self.devices = dict(ac=False, heater=False, light=False, power=True, vent=True)
        self.mapping = list(DEVICES[:3 if case.stage < 3 else 5])
        panel_rng = random.Random(seed_for(case.seed, "panel"))
        if case.mode != "fixed":
            panel_rng.shuffle(self.mapping)
        self.next_mapping = self.mapping.copy()
        # A nonzero cyclic rotation always moves every device.
        shift = panel_rng.randrange(1, len(self.mapping))
        self.next_mapping = self.mapping[shift:] + self.mapping[:shift]
        self.last_click = None
        self.delay = 0 if case.stage == 1 else rng.randint(1, 3)
        self.pending = []
        if case.stage >= 3:
            self.devices.update(power=rng.choice((True, False)), vent=rng.choice((True, False)))

    @property
    def done(self):
        return self.death is not None or (self.horizon is not None and self.tick >= self.horizon)

    @property
    def impairment(self):
        return self.cfg["max_impairment"] * (1 - self.health)

    def observe(self):
        low, high = self.cfg["comfort"]
        d = self.devices
        values = [self.temp < low, low <= self.temp <= high, self.temp > high,
                  self.velocity > 0.05, self.velocity < -0.05, self.distress, self.relief,
                  d["power"] and d["vent"] and d["ac"], d["power"] and d["light"], d["power"]]
        return tuple(values + [self.last_click == i for i in range(5)])

    def expose(self):
        prior = self.health
        low, high = self.cfg["safe"]
        excess = max(low - self.temp, self.temp - high, 0)
        self.distress = excess > 0
        if self.temp <= self.cfg["lethal"][0] or self.temp >= self.cfg["lethal"][1]:
            self.health, self.death = 0.0, "lethal_cold" if self.temp <= low else "lethal_heat"
        elif excess:
            self.health = max(0.0, self.health - self.cfg["injury_per_degree"] * excess)
            if self.health == 0:
                self.death = "cumulative_injury"
        else:
            self.health = min(1.0, self.health + self.cfg["recovery"])
        self.relief = self.health > prior

    def step(self, button):
        if self.done:
            raise ValueError("lifetime has ended")
        if button is not None and (type(button) is not int or not 0 <= button < len(self.mapping)):
            raise ValueError("invalid physical button")
        self.last_click = button
        if button is not None:
            self.pending.append((self.tick + self.delay, self.mapping[button]))
        while self.pending and self.pending[0][0] <= self.tick:
            _, device = self.pending.pop(0)
            self.devices[device] = not self.devices[device]
        d, c = self.devices, self.cfg
        ac = d["power"] and d["vent"] and d["ac"]
        heater = d["power"] and d["heater"]
        ambient = self.ambient
        if self.case.stage >= 2:
            ambient += 6 * math.sin(self.phase + self.tick * 0.09)
        drive = c["leak"] * (ambient - self.temp) + c["heating"] * heater - c["cooling"] * ac
        self.velocity = c["inertia"] * self.velocity + (1 - c["inertia"]) * drive
        self.temp += self.velocity
        power = c["device_energy"]
        self.energy += power["ac"] * ac + power["heater"] * heater + power["light"] * (d["power"] and d["light"])
        self.tick += 1
        self.expose()
        if self.case.mode == "remap" and self.tick == self.remap_tick:
            self.mapping = self.next_mapping.copy()


def reference_action(room):
    """A privileged thermostat used solely to check scenario feasibility."""
    if room.pending:
        return None
    d = room.devices
    if not d["power"]:
        return room.mapping.index("power")
    if not d["vent"]:
        return room.mapping.index("vent")
    predicted = room.temp + (room.delay + 1) * room.velocity
    mid = sum(room.cfg["comfort"]) / 2
    ac = predicted > mid + (0 if d["ac"] else 0.5)
    heat = predicted < mid - (0 if d["heater"] else 0.5)
    for device, desired in (("heater", heat), ("ac", ac)):
        if d[device] and not desired:
            return room.mapping.index(device)
    for device, desired in (("heater", heat), ("ac", ac)):
        if desired and not d[device]:
            return room.mapping.index(device)
    return None
