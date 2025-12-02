import json
import random
from typing import List, Dict, Any

ALPHA = 0.12
GAMMA = 0.99
EPSILON_START = 1.0
EPSILON_DECAY = 0.99995
EPSILON_MIN = 0.01


class QLearningTable:
    def __init__(self, actions: List[int]):
        self.actions = actions
        self.lr = ALPHA
        self.gamma = GAMMA
        self.epsilon = EPSILON_START
        self.epsilon_decay = EPSILON_DECAY
        self.min_epsilon = EPSILON_MIN
        self.q_table: Dict[str, List[float]] = {}
        self.eval_mode = False
        self.algo_name = "Q-learning"

    def _ensure(self, s: str):
        s = str(s)
        if s not in self.q_table:
            self.q_table[s] = [0.0 for _ in self.actions]

    def choose_action(self, s: str) -> int:
        self._ensure(s)
        if (not self.eval_mode) and random.random() < self.epsilon:
            return random.choice(self.actions)
        q = self.q_table[s]
        return max(range(len(q)), key=lambda a: (q[a], -a))

    def learn(self, s: str, a: int, r: float, s_: str):
        self._ensure(s)
        qsa = self.q_table[s][a]
        if s_ == 'terminal':
            target = r
        else:
            self._ensure(s_)
            target = r + self.gamma * max(self.q_table[s_])
        self.q_table[s][a] += self.lr * (target - qsa)

    def save(self, path: str):
        payload: Dict[str, Any] = {
            "algo": self.algo_name,
            "state_format": "grid_rc_bitmask",
            "params": {
                "lr": self.lr,
                "gamma": self.gamma,
                "epsilon": self.epsilon,
                "epsilon_decay": self.epsilon_decay,
                "epsilon_min": self.min_epsilon,
            },
            "actions": self.actions,
            "table": self.q_table,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)

    def load(self, path: str):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.actions = data["actions"]
        self.q_table = {
            k: list(map(float, v)) for k, v in data["table"].items()
        }
        p = data.get("params", {})
        self.lr = float(p.get("lr", self.lr))
        self.gamma = float(p.get("gamma", self.gamma))
        self.epsilon = float(p.get("epsilon", self.epsilon))
        self.epsilon_decay = float(p.get("epsilon_decay", self.epsilon_decay))
        self.min_epsilon = float(p.get("epsilon_min", self.min_epsilon))
        self.algo_name = data.get("algo", "Q-learning")

    def set_eval(self, eval_mode: bool):
        self.eval_mode = eval_mode
        if eval_mode:
            self._old_eps = self.epsilon
            self.epsilon = 0
        else:
            if hasattr(self, "_old_eps"):
                self.epsilon = self._old_eps

    def decay_epsilon(self):
        if (not self.eval_mode) and self.epsilon > self.min_epsilon:
            self.epsilon *= self.epsilon_decay
            if self.epsilon < self.min_epsilon:
                self.epsilon = self.min_epsilon


def build_agent(n_actions: int) -> QLearningTable:
    return QLearningTable(actions=list(range(n_actions)))
