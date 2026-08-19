"""strategy_robustness_kit — statistical robustness testing for trading strategy backtests.

Public surface:
    deflated_sharpe_ratio, probabilistic_sharpe_ratio  (bailey_lopez_de_prado)
    walk_forward_windows, run_walk_forward             (walk_forward)
    monte_carlo_drawdown                               (monte_carlo)
    purged_kfold_splits                                (cpcv)
"""

from .bailey_lopez_de_prado import deflated_sharpe_ratio, probabilistic_sharpe_ratio
from .cpcv import purged_kfold_splits
from .monte_carlo import MonteCarloResult, monte_carlo_drawdown
from .walk_forward import WalkForwardResult, run_walk_forward, walk_forward_windows

__all__ = [
    "MonteCarloResult",
    "WalkForwardResult",
    "deflated_sharpe_ratio",
    "monte_carlo_drawdown",
    "probabilistic_sharpe_ratio",
    "purged_kfold_splits",
    "run_walk_forward",
    "walk_forward_windows",
]

__version__ = "0.1.0"
