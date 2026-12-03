from pydantic import BaseModel
from typing import List

class StrategyPoint(BaseModel):
    pit_lap: int
    predicted_positions_gained: float

class PitWindowResponse(BaseModel):
    team: str
    baseline_pit_lap: int
    optimal_pit_lap: int
    expected_position_gain: float
    strategy_curve: List[StrategyPoint]
