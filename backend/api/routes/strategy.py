from fastapi import APIRouter, HTTPException
from backend.core.pit_window import get_team_pit_window
from backend.api.schemas import PitWindowResponse

router = APIRouter()

@router.get(
    "/pit-window/{team}",
    response_model=PitWindowResponse
)
def pit_window_strategy(team: str):
    result = get_team_pit_window(team)

    if result is None:
        raise HTTPException(
            status_code=404,
            detail="No pit strategy data available for this team"
        )

    return result
