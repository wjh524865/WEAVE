"""The paper's Segment-level comparison strategies."""
from baselines.no_migration import NoMigrationPolicy
from baselines.balance import BalanceMigrationPolicy
from baselines.resources import BaselineSearchConfig
from baselines.curve_cluster import CurveClusterConfig, CurveClusterMigrationPolicy

__all__ = ["NoMigrationPolicy", "BalanceMigrationPolicy", "BaselineSearchConfig",
           "CurveClusterConfig", "CurveClusterMigrationPolicy"]
