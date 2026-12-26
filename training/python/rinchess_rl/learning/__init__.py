"""Learning action values from games. Needs PyTorch.

``Agent`` combines a network with what it may see.
"""

from rinchess_rl.learning.agent import Agent, InputPolicy, load_agent, save_agent

__all__ = ["Agent", "InputPolicy", "load_agent", "save_agent"]
