"""
Abstract Warning Policy Interface.

Defines the contract for collision-risk evaluation strategies (UC-09).
Decouples pure risk assessment algorithms from warning engine orchestration.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Union

from src.core.dto import CollisionRiskState, KinematicsData


class IWarningPolicy(ABC):
    """
    Abstract strategy interface for collision-risk evaluation (UC-09 actor).
    """

    @abstractmethod
    def evaluate_risk(
        self,
        kinematics: Optional[KinematicsData],
        timestamp: float,
    ) -> CollisionRiskState:
        """
        Evaluates instantaneous kinematic data against configured risk criteria.

        Args:
            kinematics: Longitudinal motion data for the designated CIPV.
            timestamp: Evaluation frame epoch timestamp in seconds.

        Returns:
            CollisionRiskState detailing evaluated severity and error flags.
        """
        pass

    @abstractmethod
    def update_config(
        self,
        config: Union[Any, Dict[str, Any]],
    ) -> None:
        """
        Updates policy parameters during runtime.

        Args:
            config: Policy-specific configuration object or parameter dictionary.
        """
        pass

    @property
    @abstractmethod
    def config(self) -> Any:
        """Exposes active threshold configuration for telemetry and inspection."""
        pass
