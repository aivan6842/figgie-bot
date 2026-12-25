"""Locations shared by the research entry points."""

from pathlib import Path

RESEARCH_ROOT = Path(__file__).resolve().parent
EXPERIMENTS = RESEARCH_ROOT / "experiments"
ARTIFACTS = RESEARCH_ROOT / "artifacts"
BEHAVIOR_ARTIFACTS = ARTIFACTS / "behavior_cloning"
STRATEGY_ARTIFACTS = ARTIFACTS / "strategy_rl"
