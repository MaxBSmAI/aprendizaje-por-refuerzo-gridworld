"""
run_stochastic_experiment.py

Experimento para la Pregunta 2:
Comparación entre Q-learning y SARSA en un entorno GridWorld con acciones
estocásticas (slippery actions), incluyendo visualización de:

- Curvas de aprendizaje (recompensa acumulada por episodio).
- Políticas greedy inducidas por Q(s, a).
- Mapas de valor V(s) = max_a Q(s, a).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List

import numpy as np

# ---------------------------------------------------------------------
# Asegurar importaciones desde src/
# ---------------------------------------------------------------------
THIS_DIR = Path(__file__).resolve().parent      # .../src/experiments
SRC_ROOT = THIS_DIR.parent                      # .../src

if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

# Imports del proyecto
from agents.q_learning import QLearningConfig, train_q_learning           # type: ignore
from agents.sarsa import SARSAConfig, train_sarsa                         # type: ignore
from utils.stochastic_wrapper import load_stochastic_env                  # type: ignore
from utils.environment_loader import load_env                             # type: ignore
from utils.plotter import plot_two_curves                                 # type: ignore
from utils.policy_visualization import (                                  # type: ignore
    plot_policy_on_grid,
    plot_value_heatmap,
)


def main() -> None:
    print("[INFO] Experimento estocástico: acciones que fallan (slippery actions)")

    # -------------------------------------------------------------
    # Configuración hiperparámetros
    # -------------------------------------------------------------
    q_config = QLearningConfig()
    q_config.alpha = 0.1
    q_config.gamma = 0.99
    q_config.epsilon_start = 0.2
    q_config.epsilon_min = 0.01
    q_config.epsilon_decay = 0.995
    q_config.num_episodes = 500
    q_config.max_steps_per_episode = 200
    q_config.seed = 42

    s_config = SARSAConfig()
    s_config.alpha = 0.1
    s_config.gamma = 0.99
    s_config.epsilon_start = 0.2
    s_config.epsilon_min = 0.01
    s_config.epsilon_decay = 0.995
    s_config.num_episodes = 500
    s_config.max_steps_per_episode = 200
    s_config.seed = 123

    SLIP_PROB = 0.2
    MAP_FILENAME = "map1.txt"

    # -------------------------------------------------------------
    # Crear entornos estocásticos
    # -------------------------------------------------------------
    print(f"[INFO] Cargando GridWorld-v0 estocástico con slip_prob={SLIP_PROB}")
    env_q = load_stochastic_env(MAP_FILENAME, slip_prob=SLIP_PROB, seed=q_config.seed)
    env_s = load_stochastic_env(MAP_FILENAME, slip_prob=SLIP_PROB, seed=s_config.seed)

    # -------------------------------------------------------------
    # Entrenamiento
    # -------------------------------------------------------------
    print("[INFO] Entrenando Q-learning en GridWorld estocástico ...")
    q_agent, q_rewards, q_info = train_q_learning(env_q, q_config)
    env_q.close()

    print("[INFO] Entrenando SARSA en GridWorld estocástico ...")
    s_agent, s_rewards, s_info = train_sarsa(env_s, s_config)
    env_s.close()

    # -------------------------------------------------------------
    # Resumen numérico
    # -------------------------------------------------------------
    def last_mean(rewards: List[float], k: int = 20) -> float:
        if len(rewards) < k:
            return float(np.mean(rewards))
        return float(np.mean(rewards[-k:]))

    print("\n[RESULTADOS ENTORNO ESTOCÁSTICO]")
    print(
        f"Q-learning: recompensa media últimos 20 episodios "
        f"= {last_mean(q_rewards):.3f}"
    )
    print(
        f"SARSA    : recompensa media últimos 20 episodios "
        f"= {last_mean(s_rewards):.3f}"
    )
    print(
        f"Q-learning: epsilon final = "
        f"{q_info.get('final_epsilon', float('nan')):.4f}"
    )
    print(
        f"SARSA    : epsilon final = "
        f"{s_info.get('final_epsilon', float('nan')):.4f}"
    )

    # -------------------------------------------------------------
    # Directorio de salida
    # -------------------------------------------------------------
    out_dir = Path("resultados") / "stochastic"
    out_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------
    # Gráfico de curvas de aprendizaje
    # -------------------------------------------------------------
    out_path_curve = out_dir / "q_vs_sarsa_stochastic_rewards.png"

    plot_two_curves(
        values_a=q_rewards,
        values_b=s_rewards,
        label_a="Q-learning",
        label_b="SARSA",
        title=f"Curva de aprendizaje en GridWorld estocástico ({MAP_FILENAME})",
        xlabel="Episodio",
        ylabel="Recompensa acumulada",
        save_path=str(out_path_curve),
        smooth_window=20,
    )

    print(f"[INFO] Gráfico de recompensas guardado en: {out_path_curve}")

    # -------------------------------------------------------------
    # Visualización de políticas y función de valor
    # (sobre un entorno limpio/determinista, pero entrenado en estocástico)
    # -------------------------------------------------------------
    print("[INFO] Generando visualizaciones de políticas y valores ...")
    env_vis = load_env(MAP_FILENAME, seed=0)  # entorno sin ruido, solo para visualizar

    # Q-learning (entrenado en entorno estocástico)
    plot_policy_on_grid(
        env_vis,
        q_agent.Q,
        title="Política greedy Q-learning (entorno estocástico)",
        save_path=str(out_dir / "policy_qlearning_stochastic.png"),
    )
    plot_value_heatmap(
        env_vis,
        q_agent.Q,
        title="V(s) Q-learning (entorno estocástico)",
        save_path=str(out_dir / "value_qlearning_stochastic.png"),
    )

    # SARSA (entrenado en entorno estocástico)
    plot_policy_on_grid(
        env_vis,
        s_agent.Q,
        title="Política greedy SARSA (entorno estocástico)",
        save_path=str(out_dir / "policy_sarsa_stochastic.png"),
    )
    plot_value_heatmap(
        env_vis,
        s_agent.Q,
        title="V(s) SARSA (entorno estocástico)",
        save_path=str(out_dir / "value_sarsa_stochastic.png"),
    )

    env_vis.close()
    print("[INFO] Visualizaciones de políticas y valores generadas.")


if __name__ == "__main__":
    main()
