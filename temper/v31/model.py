"""A small on-policy actor–critic. Rows are independent controller lifetimes."""
import numpy as np

from temper.v3.room import DEVICES, SENSES

HIDDEN = 23
ACTIONS = 1 + len(DEVICES)  # wait, followed by physical buttons in port order
INPUTS = len(SENSES)
WINDOW = 32
DISCOUNT = 0.99
GAE = 0.95
ENTROPY = 0.01
LEARNING_RATE = 0.0007


def initialize(seed):
    rng = np.random.default_rng(seed)
    recurrent = np.linalg.qr(rng.normal(size=(HIDDEN, HIDDEN)))[0]
    cell = np.vstack((rng.normal(0, 1 / INPUTS**0.5, (INPUTS, HIDDEN)),
                      0.8 * recurrent, np.zeros(HIDDEN)))
    head = rng.normal(0, 0.03, (HIDDEN + 1, ACTIONS + 1))
    head[-1] = 0
    return {"cell": cell, "head": head}


def policy(weights, senses, hidden, impairment, wait, buttons, rng, *, greedy=False):
    """Update memory even while the motor cooldown prevents a decision."""
    n = len(hidden)
    inputs = np.column_stack((senses, hidden, np.ones(n)))
    raw = np.tanh(inputs @ weights["cell"])
    keep = rng.random(raw.shape) >= impairment[:, None]
    state = raw * keep
    features = np.column_stack((state, np.ones(n)))
    readout = features @ weights["head"]
    logits = readout[:, :buttons + 1]
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    if greedy:
        choice = probs.argmax(axis=1)
    else:
        draws = rng.random((n, 1))
        choice = np.minimum((draws > probs.cumsum(axis=1)).sum(axis=1), buttons)
    can_choose = wait == 0
    press = can_choose & (choice > 0) & (rng.random(n) >= impairment)
    action = np.where(press, choice - 1, -1)
    next_wait = np.where(press, 3, np.maximum(0, wait - 1))
    cache = (inputs, features, (1 - raw * raw) * keep, probs, choice,
             can_choose, readout[:, -1])
    return state, next_wait, action, cache


def backward(weights, steps, bootstrap, gradients):
    """Accumulate a 32-step truncated recurrent gradient with masked GAE targets."""
    later_value = bootstrap
    advantage = np.zeros_like(bootstrap)
    future_hidden = np.zeros((len(bootstrap), HIDDEN))
    for cache, reward, active, continues in reversed(steps):
        inputs, features, derivative, probs, choice, can_choose, value = cache
        delta = reward + DISCOUNT * continues * later_value - value
        advantage = active * (delta + DISCOUNT * GAE * continues * advantage)
        # Differentiate policy loss and entropy with advantage held constant.
        d_logits = probs.copy()
        d_logits[np.arange(len(probs)), choice] -= 1
        d_logits *= advantage[:, None]
        log_p = np.log(np.maximum(probs, 1e-300))
        d_logits += ENTROPY * probs * (log_p - (probs * log_p).sum(axis=1, keepdims=True))
        d_logits *= (active & can_choose)[:, None]
        d_head = np.zeros((len(probs), ACTIONS + 1))
        d_head[:, :probs.shape[1]] = d_logits
        d_head[:, -1] = -0.5 * advantage
        gradients["head"] += features.T @ d_head
        d_cell = (d_head @ weights["head"][:-1].T + future_hidden) * derivative
        d_cell *= active[:, None]
        gradients["cell"] += inputs.T @ d_cell
        future_hidden = d_cell @ weights["cell"][INPUTS:-1].T
        later_value = value


def adam(weights, gradients, first, second, step, ticks):
    norm = sum(np.sum((g / ticks)**2) for g in gradients.values())**0.5
    for name, weight in weights.items():
        grad = gradients[name] / (ticks * max(1.0, norm))
        first[name] *= 0.9
        first[name] += 0.1 * grad
        second[name] *= 0.999
        second[name] += 0.001 * grad**2
        corrected = first[name] / (1 - 0.9**step)
        weight -= LEARNING_RATE * corrected / (np.sqrt(second[name] / (1 - 0.999**step)) + 1e-8)
