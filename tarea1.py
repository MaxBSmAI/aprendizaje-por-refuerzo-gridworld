"""
tarea1.py - Aprendizaje por Refuerzo en GridWorld

Implementa y compara Q-learning y SARSA en el entorno GridWorld-v0
(usando el paquete GridWorldEnvs instalado como gym_gridworld).

Requisitos:
    - Python 3.8.x
    - gym==0.21.0
    - numpy==1.23.5
    - pyglet==1.5.11
    - gym_gridworld (desde GridWorldEnvs)

Ejecución recomendada (desde la raíz del proyecto):

    cd "C:\\Users\\mburg\\OneDrive - Doctorado en Inteligencia Artificial\\Proyectos\\aprendizaje-por-refuerzo-gridworld"
    Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
    .\\RL\\Scripts\\Activate.ps1
    python tarea1.py

"""

import os
import random
from typing import Tuple, List, Dict

import gym
import gym_gridworld  # importa y registra los entornos
import numpy as np
import matplotlib.pyplot as plt


# ----------------------------------------------------------------------
# Utilidades
# ----------------------------------------------------------------------
def make_env(render_mode: bool = False) -> gym.Env:
    """
    Crea el entorno GridWorld-v0.

    Si render_mode=True, se podría adaptar para mostrar la ventana
    (según el GridWorld.py que entregue el profesor).
    """
    env = gym.make("GridWorld-v0")
    return env


def epsilon_greedy(Q: np.ndarray, state: int, epsilon: float) -> int:
    """
    Política epsilon-greedy sobre una Q-table.

    Q: matriz (n_states, n_actions)
    state: estado actual (int)
    epsilon: probabilidad de explorar
    """
    if np.random.rand() < epsilon:
        # Explorar
        return np.random.randint(Q.shape[1])
    else:
        # Explotar
        return int(np.argmax(Q[state]))


def run_q_learning(
    num_episodes: int = 100,
    alpha: float = 0.1,
    gamma: float = 0.99,
    epsilon: float = 1.0,
    epsilon_min: float = 0.05,
    epsilon_decay: float = 0.995,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """
    Entrena un agente Q-learning en GridWorld-v0.

    Devuelve un diccionario con:
        - 'Q': Q-table final
        - 'rewards': recompensas por episodio
        - 'steps': pasos por episodio
    """
    env = make_env()

    # Semillas para reproducibilidad
    env.seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    n_states = env.observation_space.n
    n_actions = env.action_space.n

    Q = np.zeros((n_states, n_actions), dtype=np.float32)

    rewards_per_episode = np.zeros(num_episodes, dtype=np.float32)
    steps_per_episode = np.zeros(num_episodes, dtype=np.int32)

    for ep in range(num_episodes):
        state = env.reset()
        done = False
        total_reward = 0.0
        steps = 0

        while not done:
            action = epsilon_greedy(Q, state, epsilon)
            next_state, reward, done, info = env.step(action)

            # Actualización Q-learning (off-policy)
            best_next_action = np.argmax(Q[next_state])
            td_target = reward + gamma * Q[next_state, best_next_action] * (0.0 if done else 1.0)
            td_error = td_target - Q[state, action]
            Q[state, action] += alpha * td_error

            state = next_state
            total_reward += reward
            steps += 1

        # Decaimiento de epsilon
        epsilon = max(epsilon_min, epsilon * epsilon_decay)

        rewards_per_episode[ep] = total_reward
        steps_per_episode[ep] = steps

    env.close()

    return {
        "Q": Q,
        "rewards": rewards_per_episode,
        "steps": steps_per_episode,
    }


def run_sarsa(
    num_episodes: int = 500,
    alpha: float = 0.1,
    gamma: float = 0.99,
    epsilon: float = 1.0,
    epsilon_min: float = 0.05,
    epsilon_decay: float = 0.995,
    seed: int = 123,
) -> Dict[str, np.ndarray]:
    """
    Entrena un agente SARSA en GridWorld-v0.

    Devuelve un diccionario con:
        - 'Q': Q-table final
        - 'rewards': recompensas por episodio
        - 'steps': pasos por episodio
    """
    env = make_env()

    env.seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    n_states = env.observation_space.n
    n_actions = env.action_space.n

    Q = np.zeros((n_states, n_actions), dtype=np.float32)

    rewards_per_episode = np.zeros(num_episodes, dtype=np.float32)
    steps_per_episode = np.zeros(num_episodes, dtype=np.int32)

    for ep in range(num_episodes):
        state = env.reset()
        action = epsilon_greedy(Q, state, epsilon)
        done = False
        total_reward = 0.0
        steps = 0

        while not done:
            next_state, reward, done, info = env.step(action)
            next_action = epsilon_greedy(Q, next_state, epsilon) if not done else 0

            # Actualización SARSA (on-policy)
            td_target = reward + gamma * Q[next_state, next_action] * (0.0 if done else 1.0)
            td_error = td_target - Q[state, action]
            Q[state, action] += alpha * td_error

            state = next_state
            action = next_action
            total_reward += reward
            steps += 1

        epsilon = max(epsilon_min, epsilon * epsilon_decay)

        rewards_per_episode[ep] = total_reward
        steps_per_episode[ep] = steps

    env.close()

    return {
        "Q": Q,
        "rewards": rewards_per_episode,
        "steps": steps_per_episode,
    }


# ----------------------------------------------------------------------
# Gráficos
# ----------------------------------------------------------------------
def moving_average(x: np.ndarray, window: int = 20) -> np.ndarray:
    """
    Promedio móvil simple para suavizar las curvas de recompensa.
    """
    if window <= 1:
        return x
    cumsum = np.cumsum(np.insert(x, 0, 0))
    return (cumsum[window:] - cumsum[:-window]) / float(window)


def plot_learning_curves(
    rewards_q: np.ndarray,
    rewards_sarsa: np.ndarray,
    out_dir: str = "resultados",
    window: int = 20,
) -> None:
    """
    Grafica las curvas de recompensa por episodio (y suavizadas)
    para Q-learning y SARSA.
    """
    os.makedirs(out_dir, exist_ok=True)

    episodes = np.arange(1, len(rewards_q) + 1)

    plt.figure(figsize=(10, 6))
    plt.plot(episodes, rewards_q, alpha=0.3, label="Q-learning (recompensa episodio)")
    plt.plot(episodes, rewards_sarsa, alpha=0.3, label="SARSA (recompensa episodio)")

    ma_q = moving_average(rewards_q, window)
    ma_sarsa = moving_average(rewards_sarsa, window)
    plt.plot(
        episodes[window - 1 :],
        ma_q,
        label=f"Q-learning (media móvil {window})",
        linewidth=2,
    )
    plt.plot(
        episodes[window - 1 :],
        ma_sarsa,
        label=f"SARSA (media móvil {window})",
        linewidth=2,
    )

    plt.xlabel("Episodio")
    plt.ylabel("Recompensa acumulada")
    plt.title("Curvas de aprendizaje en GridWorld-v0")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    out_path = os.path.join(out_dir, "curvas_aprendizaje_q_vs_sarsa.png")
    plt.savefig(out_path, dpi=200)
    plt.close()

    print(f"[INFO] Figura guardada en: {out_path}")


# ----------------------------------------------------------------------
# main()
# ----------------------------------------------------------------------
def main():
    # Hiperparámetros base (puedes ajustarlos más adelante para la pregunta 1)
    num_episodes = 100
    alpha = 0.1
    gamma = 0.99
    epsilon_inicial = 1.0
    epsilon_min = 0.05
    epsilon_decay = 0.995

    print("[INFO] Entrenando Q-learning...")
    q_results = run_q_learning(
        num_episodes=num_episodes,
        alpha=alpha,
        gamma=gamma,
        epsilon=epsilon_inicial,
        epsilon_min=epsilon_min,
        epsilon_decay=epsilon_decay,
        seed=42,
    )

    print("[INFO] Entrenando SARSA...")
    sarsa_results = run_sarsa(
        num_episodes=num_episodes,
        alpha=alpha,
        gamma=gamma,
        epsilon=epsilon_inicial,
        epsilon_min=epsilon_min,
        epsilon_decay=epsilon_decay,
        seed=123,
    )

    # Gráficos
    plot_learning_curves(
        q_results["rewards"],
        sarsa_results["rewards"],
        out_dir="resultados",
        window=20,
    )

    print("[INFO] Entrenamiento completado.")
    print("[INFO] Puedes usar las Q-tables q_results['Q'] y sarsa_results['Q'] para análisis adicionales.")


if __name__ == "__main__":
    main()
