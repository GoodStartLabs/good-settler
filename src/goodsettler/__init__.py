"""Good Settler: a 4-player Catan agent."""
from .engine import Game, NUM_ACTIONS, OBS_SIZE
from .model import GoodSettlerNet, ModelConfig, load_model
from .agent import Agent
from .rules import OnlineRules, RuleSet, make_rules
from .selfplay import RandomPlayer, play_game

__version__ = "1.0.0"
__all__ = ["Agent", "Game", "GoodSettlerNet", "ModelConfig", "OnlineRules", "RandomPlayer", "RuleSet",
           "load_model", "make_rules", "play_game", "NUM_ACTIONS", "OBS_SIZE", "__version__"]
