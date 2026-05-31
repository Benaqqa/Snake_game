"""
Démonstration : joue une partie avec le meilleur agent évolué et affiche
le déroulé en mode texte (utile pour la soutenance / vérification visuelle).

Usage :
    python experiments/play.py [seed]
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from snake_evo.env import SnakeEnv
from snake_evo.network import MLPPolicy
from snake_evo.agents import GeneticAgent

RESULTS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 900000
    genome = np.load(os.path.join(RESULTS, "best_genome.npy"))
    policy = MLPPolicy(11, 16, 3)
    agent = GeneticAgent(genome, policy)

    env = SnakeEnv(grid_size=12, n_obstacles=6, dynamic=True,
                   render_mode="ansi", seed=seed)
    obs, info = env.reset(seed=seed)

    print(env.render())
    done = False
    while not done:
        action = agent.act(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        os.system("clear")
        print(env.render())
        time.sleep(0.08)
    print(f"Partie terminée — score final : {info['score']}, "
          f"pas : {env.steps}, cause : {info.get('cause', 'fin')}")


if __name__ == "__main__":
    main()
