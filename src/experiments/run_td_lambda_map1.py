"""
run_td_lambda_map1.py

Experimento para la Pregunta 4:
Comparación entre SARSA(λ) y Watkins Q(λ) usando el mapa map1.txt.

Incluye:
- Curva de aprendizaje (recompensa acumulada por episodio).
- Visualización de la política greedy.
- Mapa de valores V(s) para cada técnica.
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

# ---------------------------------------------------------------------
# Imports del proyecto
# ---------------------------------------------------------------------
from agents.td_lambda import (                   # type: ignore
    TDLambdaConfig,
    train_sarsa_lambda,
    train_q_lambda,
)
from utils.environment_loader import load_env    # type: ignore
from utils.plotter import plot_two_curves        # type: ignore
from utils.policy_visualization import (         # type: ignore
    plot_policy_on_grid,
    plot_value_heatmap,
)


def main() -> None:
    print("[INFO] Experimento TD(λ) en map1.txt (SARSA(λ) vs Watkins Q(λ))")

    MAP_FILENAME = "map1.txt"

    # ================================================================
    # CONFIGURACIÓN COMÚN DE TD(λ)
    # ================================================================
    cfg = TDLambdaConfig()
    cfg.alpha = 0.1
    cfg.gamma = 0.99
    cfg.lam = 0.9
    cfg.epsilon_start = 0.2
    cfg.epsilon_min = 0.01
    cfg.epsilon_decay = 0.995
    cfg.num_episodes = 500
    cfg.max_steps_per_episode = 200

    # ================================================================
    # SARSA(λ)
    # ================================================================
    print("[INFO] Cargando entorno para SARSA(λ) ...")
    env_s = load_env(MAP_FILENAME, seed=42)
    cfg.seed = 42
    print("[INFO] Entrenando SARSA(λ) ...")
    sarsa_agent, sarsa_rewards, sarsa_info = train_sarsa_lambda(env_s, cfg)
    env_s.close()

    # ================================================================
    # WATKINS Q(λ)
    # ================================================================
    print("[INFO] Cargando entorno para Watkins Q(λ) ...")
    env_q = load_env(MAP_FILENAME, seed=123)
    cfg.seed = 123
    print("[INFO] Entrenando Watkins Q(λ) ...")
    q_agent, q_rewards, q_info = train_q_lambda(env_q, cfg)
    env_q.close()

    # ================================================================
    # RESUMEN PARA EL INFORME
    # ================================================================
    def last_mean(xs: List[float], k: int = 10) -> float:
        if len(xs) < k:
            return float(np.mean(xs))
        return float(np.mean(xs[-k:]))

    print("\n===== RESULTADOS TD(λ) en map1 =====")
    print(f"Media últimos 10 episodios - SARSA(λ): {last_mean(sarsa_rewards):.3f}")
    print(f"Media últimos 10 episodios - Q(λ):     {last_mean(q_rewards):.3f}")
    print(
        f"Epsilon final SARSA(λ): "
        f"{sarsa_info.get('final_epsilon', float('nan')):.4f}"
    )
    print(
        f"Epsilon final Q(λ):     "
        f"{q_info.get('final_epsilon', float('nan')):.4f}"
    )

    # ================================================================
    # GRÁFICO DE CURVAS DE APRENDIZAJE
    # ================================================================
    out_dir = Path("resultados") / "td_lambda" / "map1"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path_curve = out_dir / "sarsa_lambda_vs_q_lambda_map1_rewards.png"

    plot_two_curves(
        values_a=sarsa_rewards,
        values_b=q_rewards,
        label_a="SARSA(λ)",
        label_b="Watkins Q(λ)",
        title="TD(λ) en GridWorld (map1.txt)",
        xlabel="Episodio",
        ylabel="Recompensa acumulada",
        save_path=str(out_path_curve),
        smooth_window=20,
    )

    print(f"[INFO] Gráfico de recompensas guardado en: {out_path_curve}")

    # ================================================================
    # VISUALIZACIÓN DE POLÍTICAS Y VALORES
    # ================================================================
    print("[INFO] Generando visualizaciones de políticas y valores ...")
    env_vis = load_env(MAP_FILENAME, seed=0)

    # SARSA(λ)
    plot_policy_on_grid(
        env_vis,
        sarsa_agent.Q,
        title="Política greedy SARSA(λ) (map1)",
        save_path=str(out_dir / "policy_sarsa_lambda_map1.png"),
    )
    plot_value_heatmap(
        env_vis,
        sarsa_agent.Q,
        title="V(s) SARSA(λ) (map1)",
        save_path=str(out_dir / "value_sarsa_lambda_map1.png"),
    )

    # Watkins Q(λ)
    plot_policy_on_grid(
        env_vis,
        q_agent.Q,
        title="Política greedy Watkins Q(λ) (map1)",
        save_path=str(out_dir / "policy_q_lambda_map1.png"),
    )
    plot_value_heatmap(
        env_vis,
        q_agent.Q,
        title="V(s) Watkins Q(λ) (map1)",
        save_path=str(out_dir / "value_q_lambda_map1.png"),
    )

    env_vis.close()
    print("[INFO] Visualizaciones de políticas y valores generadas.")


if __name__ == "__main__":
    main()
