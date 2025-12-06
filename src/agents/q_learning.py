"""
q_learning.py

Implementación de un agente Q-learning tabular y una función genérica
de entrenamiento para entornos de OpenAI Gym con espacios discretos
(observation_space.n y action_space.n), como GridWorld-v0.

Este módulo será la base para:
    - Pregunta 1: Q-learning en map1 y map2
    - Pregunta 2: Q-learning en entorno estocástico
    - Pregunta 3: Comparación con Double Q-learning
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple, List, Optional, Dict, Any

import numpy as np


@dataclass
class QLearningConfig:
    """
    Hiperparámetros y opciones del entrenamiento Q-learning.
    """
    alpha: float = 0.1          # tasa de aprendizaje
    gamma: float = 0.99         # factor de descuento
    epsilon_start: float = 0.1  # epsilon inicial para ε-greedy
    epsilon_min: float = 0.01   # epsilon mínimo
    epsilon_decay: float = 0.995  # factor de decaimiento por episodio
    num_episodes: int = 500     # número de episodios de entrenamiento
    max_steps_per_episode: int = 200  # límite de pasos por episodio
    seed: Optional[int] = None  # semilla para reproducibilidad


class QLearningAgent:
    """
    Agente Q-learning tabular.

    Mantiene una tabla Q[s, a] y actualiza sus valores mediante la
    ecuación de Bellman. Usa una política ε-greedy para explorar.
    """

    def __init__(
        self,
        n_states: int,
        n_actions: int,
        alpha: float,
        gamma: float,
        epsilon: float,
        epsilon_min: float,
        epsilon_decay: float,
        seed: Optional[int] = None,
    ) -> None:
        self.n_states = n_states
        self.n_actions = n_actions

        self.alpha = alpha
        self.gamma = gamma

        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        # Inicialización de la tabla Q
        self.Q = np.zeros((n_states, n_actions), dtype=np.float64)

        # Generador de números aleatorios (para reproducibilidad)
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    # Métodos principales del agente
    # ------------------------------------------------------------------
    def choose_action(self, state: int) -> int:
        """
        Selecciona una acción usando política ε-greedy.
        """
        if self.rng.random() < self.epsilon:
            # Exploración
            return self.rng.integers(self.n_actions)
        # Explotación
        return int(np.argmax(self.Q[state]))

    def update(self, s: int, a: int, r: float, s_next: int, done: bool) -> None:
        """
        Actualización Q-learning:
            Q(s,a) ← Q(s,a) + α [ r + γ max_a' Q(s',a') - Q(s,a) ]
        """
        best_next = 0.0 if done else np.max(self.Q[s_next])
        td_target = r + self.gamma * best_next
        td_error = td_target - self.Q[s, a]

        self.Q[s, a] += self.alpha * td_error

    def decay_epsilon(self) -> None:
        """
        Aplica decaimiento multiplicativo a epsilon,
        acotándolo por epsilon_min.
        """
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def reset_Q(self) -> None:
        """
        Reinicia la tabla Q a ceros (por si se quiere reentrenar).
        """
        self.Q.fill(0.0)


# ----------------------------------------------------------------------
# Función de entrenamiento genérica
# ----------------------------------------------------------------------
def train_q_learning(
    env,
    config: QLearningConfig,
) -> Tuple[QLearningAgent, List[float], Dict[str, Any]]:
    """
    Entrena un agente Q-learning en un entorno Gym discreto.

    Parámetros
    ----------
    env : gym.Env
        Entorno compatible con Gym (observation_space.n, action_space.n).
    config : QLearningConfig
        Hiperparámetros y configuración del entrenamiento.

    Retorna
    -------
    agent : QLearningAgent
        Agente entrenado con la tabla Q final.
    rewards_per_episode : list[float]
        Recompensa total obtenida en cada episodio (para graficar curvas).
    info : dict
        Información adicional (por ejemplo, pasos por episodio).
    """
    # Fijamos semillas si corresponde
    if config.seed is not None:
        np.random.seed(config.seed)
        try:
            env.seed(config.seed)
        except AttributeError:
            # Algunos entornos nuevos usan env.reset(seed=...)
            pass

    n_states = env.observation_space.n
    n_actions = env.action_space.n

    agent = QLearningAgent(
        n_states=n_states,
        n_actions=n_actions,
        alpha=config.alpha,
        gamma=config.gamma,
        epsilon=config.epsilon_start,
        epsilon_min=config.epsilon_min,
        epsilon_decay=config.epsilon_decay,
        seed=config.seed,
    )

    rewards_per_episode: List[float] = []
    steps_per_episode: List[int] = []

    for episode in range(config.num_episodes):
        # Reset del entorno (Gym 0.21.0 devuelve solo obs)
        state = env.reset()
        done = False
        total_reward = 0.0
        steps = 0

        for _ in range(config.max_steps_per_episode):
            steps += 1

            action = agent.choose_action(state)
            next_state, reward, done, _ = env.step(action)

            agent.update(state, action, reward, next_state, done)

            state = next_state
            total_reward += reward

            if done:
                break

        rewards_per_episode.append(total_reward)
        steps_per_episode.append(steps)

        # Decaimiento de epsilon por episodio
        agent.decay_epsilon()

    info = {
        "steps_per_episode": steps_per_episode,
        "final_epsilon": agent.epsilon,
    }

    return agent, rewards_per_episode, info


# ----------------------------------------------------------------------
# Ejemplo de uso directo (para pruebas rápidas)
# ----------------------------------------------------------------------
if __name__ == "__main__":
    import gym
    import gym_gridworld  # asegura registrar GridWorld-v0

    # Ejemplo rápido en GridWorld-v0 con algún mapa por defecto
    env = gym.make("GridWorld-v0")

    cfg = QLearningConfig(
        alpha=0.1,
        gamma=0.99,
        epsilon_start=0.2,
        epsilon_min=0.01,
        epsilon_decay=0.995,
        num_episodes=100,
        max_steps_per_episode=200,
        seed=42,
    )

    agent, rewards, info = train_q_learning(env, cfg)

    print("Entrenamiento Q-learning finalizado.")
    print(f"Epsilon final: {info['final_epsilon']:.4f}")
    print(f"Recompensa media últimas 10 episodios: {np.mean(rewards[-10:]):.2f}")
