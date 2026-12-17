"""Sample an exported actor on a synchronized C++ state in a rule comparison."""

from functools import lru_cache

import torch


@lru_cache(maxsize=1)
def load_actor(path):
    torch.set_num_threads(1)
    return torch.jit.load(str(path), map_location="cpu").eval()


@torch.inference_mode()
def choose(model, state, rng):
    actor = state.current_player()
    actions = state.legal_actions()
    information = torch.tensor([state.information_state_tensor(actor)], dtype=torch.float32)
    legal = torch.zeros(1, state.get_game().num_distinct_actions(), dtype=torch.bool)
    legal[0, actions] = True
    logits, value = model(information, legal)
    if (logits.shape != legal.shape or value.shape != (1,)
            or not torch.isfinite(logits[legal]).all() or not -1 <= value.item() <= 1):
        raise ValueError("invalid rule-diff policy output")
    probabilities = logits.softmax(1)
    if probabilities[~legal].count_nonzero():
        raise ValueError("rule-diff policy assigned probability to an illegal action")
    selected = rng.choices(actions, weights=probabilities[0, actions].tolist())[0]
    return state.action_to_string(actor, selected)
