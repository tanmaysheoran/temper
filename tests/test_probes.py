"""Protocol instrumentation tests using a deliberately explicit test-only learner."""
import numpy as np
import pytest

from ng.probes import probe


class Observer:
    def __init__(self):
        self.weights = {}
        self.updates = 0
        self.instructions = 0
        self.last_event = {}

    def reset_episode(self):
        pass

    def observe(self, before, a, after, reward):
        self.updates += 1
        self.weights[a] = np.r_[after-before, reward]
        self.last_event = {"written": a}

    def predict(self, obs, a):
        return self.weights.get(a, np.zeros(5)), float(a in self.weights)

    def choose(self, obs):
        return min(range(1, 5), key=lambda a: self.predict(obs, a)[0][0])

    def instruction(self, obs, a, vec):
        self.instructions += 1
        self.weights[a] = vec.copy()


@pytest.mark.parametrize("level", [0, 1, 2, 5, 10])
def test_a_dose_and_blind_recall(level):
    agent = Observer()
    metrics, rows = probe("A", agent, 13, level)
    assert len(set(map(tuple, rows["mapping"]))) == 1
    assert rows["event"][-1] == "prediction"
    assert metrics["interactions"] == agent.updates == level
    assert metrics["qualified_recall"] == int(level > 0)


def test_d_never_reteaches_or_retests_by_pressing_target():
    metrics, rows = probe("D", Observer(), 22, 10)
    assert metrics["interactions"] == 11
    distractors = rows["event"] == "distractor"
    assert np.all(rows["action"][distractors] != metrics["demonstrated_button"])
    assert len(np.unique(rows["obs"][distractors, 0])) == 10
    assert metrics["initial_qualified_recall"] == metrics["qualified_recall"] == 1


def test_e_changed_pair_and_censoring():
    metrics, rows = probe("E", Observer(), 27, 8)
    assert metrics["adaptation_steps"] == 2 and metrics["censored"] == 0
    assert metrics["accuracy"] == metrics["unaffected_accuracy"] == 1.
    assert list(rows["event"]).count("corrective_demo") == 8
    assert probe("E", Observer(), 27, 0)[0]["censored"] == 1


def test_f_consequence_occurs_only_after_requested_delay():
    metrics, rows = probe("F", Observer(), 31, 3)
    physical = np.isin(rows["event"], ["teach", "wait_for_effect"])
    assert rows["action"][physical].tolist()[1:] == [0, 0, 0]
    changes = rows["next_obs"][physical, 0]-rows["obs"][physical, 0]
    assert np.allclose(changes[:-1], 0.) and changes[-1] < 0.
    assert metrics["qualified_recall"] == 0


def test_retrieval_and_composition_withheld_feedback():
    agent = Observer()
    metrics, rows = probe("C", agent, 34, 1)
    assert agent.updates == 4 and metrics["interactions"] == 5
    assert metrics["accuracy"] == 1
    agent = Observer()
    metrics, rows = probe("G", agent, 34, 1)
    assert agent.updates == 2 and metrics["interactions"] == 4
    assert rows["obs"][rows["event"] == "test_action", 3][0] == 0
    assert sorted(rows["obs"][rows["event"] == "teach", 3]) == [0, 1]


def test_instruction_is_physical_action_free_and_trace_roundtrips(tmp_path):
    agent = Observer()
    ticks = []
    metrics, rows = probe("H", agent, 11, 1, {"_recorder": lambda a, i: ticks.append(i)})
    assert metrics["teaching_interactions"] == agent.updates == 0
    assert agent.instructions == metrics["accuracy"] == 1
    assert ticks == [0]
    path = tmp_path / "trace.npz"
    np.savez_compressed(path, **rows)
    with np.load(path, allow_pickle=False) as saved:
        for k in rows:
            np.testing.assert_array_equal(saved[k], rows[k])
