"""
run_q_vs_sarsa_map1.py

Experimento para la Pregunta 1:
Comparación entre Q-learning y SARSA en el mapa map1.txt de GridWorld,
incluyendo visualización de las políticas greedy y funciones de valor.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List

import numpy as np

# ---------------------------------------------------------------------
# Asegurar que podamos importar desde src/ (agents, utils, ...)
# ---------------------------------------------------------------------
THIS_DIR = Path(__file__).resolve().parent      # .../src/experiments
SRC_ROOT = THIS_DIR.parent                      # .../src

if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

# Imports del proyecto
from agents.q_learning import QLearningConfig, train_q_learning          # type: ignore
from agents.sarsa import SARSAConfig, train_sarsa                        # type: ignore
from utils.environment_loader import load_env                            # type: ignore
from utils.plotter import plot_two_curves                                # type: ignore
from utils.policy_visualization import (                                 # type: ignore
    plot_policy_on_grid,
    plot_value_heatmap,
)


def main() -> None:
    # -------------------------------------------------------------
    # Configuración de hiperparámetros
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

    # -------------------------------------------------------------
    # Entrenamiento en map1.txt
    # -------------------------------------------------------------
    print("[INFO] Entrenando Q-learning en map1.txt ...")
    env_q = load_env("map1.txt", seed=q_config.seed)
    q_agent, q_rewards, q_info = train_q_learning(env_q, q_config)
    env_q.close()

    print("[INFO] Entrenando SARSA en map1.txt ...")
    env_s = load_env("map1.txt", seed=s_config.seed)
    s_agent, s_rewards, s_info = train_sarsa(env_s, s_config)
    env_s.close()

    # -------------------------------------------------------------
    # Resumen numérico
    # -------------------------------------------------------------
    def last_mean(rewards: List[float], k: int = 20) -> float:
        if len(rewards) < k:
            return float(np.mean(rewards))
        return float(np.mean(rewards[-k:]))

    print("\n[RESULTADOS MAP1]")
    print(
        "Q-learning: recompensa media últimos 20 episodios "
        f"= {last_mean(q_rewards):.3f}"
    )
    print(
        "SARSA    : recompensa media últimos 20 episodios "
        f"= {last_mean(s_rewards):.3f}"
    )
    print(
        "Q-learning: epsilon final = "
        f"{q_info.get('final_epsilon', float('nan')):.4f}"
    )
    print(
        "SARSA    : epsilon final = "
        f"{s_info.get('final_epsilon', float('nan')):.4f}"
    )

    # -------------------------------------------------------------
    # Gráfico de curvas de aprendizaje
    # -------------------------------------------------------------
    out_dir = Path("resultados") / "map1"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "q_vs_sarsa_rewards.png"

    plot_two_curves(
        values_a=q_rewards,
        values_b=s_rewards,
        label_a="Q-learning",
        label_b="SARSA",
        title="Curva de aprendizaje en GridWorld (map1.txt)",
        xlabel="Episodio",
        ylabel="Recompensa acumulada",
        save_path=str(out_path),
        smooth_window=20,
    )

    print(f"[INFO] Gráfico guardado en: {out_path}")

    # -------------------------------------------------------------
    # Visualización de políticas y función de valor
    # -------------------------------------------------------------
    print("[INFO] Generando visualizaciones de políticas y valores ...")
    env_vis = load_env("map1.txt", seed=0)  # entorno limpio solo para visualizar

    # Q-learning
    plot_policy_on_grid(
        env_vis,
        q_agent.Q,
        title="Política greedy Q-learning (map1)",
        save_path=str(out_dir / "policy_qlearning_map1.png"),
    )
    plot_value_heatmap(
        env_vis,
        q_agent.Q,
        title="Función de valor V(s) Q-learning (map1)",
        save_path=str(out_dir / "value_qlearning_map1.png"),
    )

    # SARSA
    plot_policy_on_grid(
        env_vis,
        s_agent.Q,
        title="Política greedy SARSA (map1)",
        save_path=str(out_dir / "policy_sarsa_map1.png"),
    )
    plot_value_heatmap(
        env_vis,
        s_agent.Q,
        title="Función de valor V(s) SARSA (map1)",
        save_path=str(out_dir / "value_sarsa_map1.png"),
    )

    env_vis.close()
    print("[INFO] Visualizaciones de políticas y valores generadas.")


if __name__ == "__main__":
    main()
