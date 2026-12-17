"""Search-free self-play and Development evaluation for the restart ladder."""

from pathlib import Path


# Keep the pre-correction /s1/ppo trajectories available for diagnosis only.
DEFAULT_RUN = Path("/s1/ppo-fixed")
S2_RUN = Path("/s2/ppo-s2")
