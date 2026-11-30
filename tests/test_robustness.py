import numpy as np
import pytest
from ng.baselines import make_agent
from ng.model import DEFAULT_GENOME
from ng.robustness import intervene


@pytest.mark.parametrize("model", ["lookup", "fast_slow"])
@pytest.mark.parametrize("arm", ["erased", "shuffled", "intact"])
def test_paired_intervention_only_changes_associative_content(model, arm):
    agent = make_agent(model, DEFAULT_GENOME, 42)
    obs = np.array([24., 0., 0., 1.])
    for i in range(1, 5):
        after = obs.copy()
        after[0] += i
        agent.observe(obs, i, after, -i*i)
    before = agent.state()
    intervene(agent, arm, 23)
    excluded = [] if arm == "intact" else ["m_keys", "m_vals", "m_fast_weights", "m_slow_weights"]
    for key,value in agent.state().items():
        if key not in excluded:
            np.testing.assert_array_equal(before[key], value, err_msg=key)
    if arm == "erased":
        result, confidence = agent.predict(obs, 2)
        assert not np.any(result) and confidence == 0.
