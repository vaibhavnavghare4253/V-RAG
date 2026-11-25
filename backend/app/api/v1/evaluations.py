from typing import Any, List
from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy import desc, select

from app.api.deps import CurrentUserDep, DbDep
from app.evaluation.runner import run_comparative_evaluation
from app.models.trace import EvaluationRun

router = APIRouter(prefix="/evaluations", tags=["Evaluations & Benchmarks"])


class EvaluationRunRequest(BaseModel):
    baseline_name: str = Field(
        default="proposed",
        pattern="^(baseline_a|baseline_b|baseline_c|adaptive|proposed)$",
    )
    dataset_name: str = Field(default="mixed_multimodal_eval", min_length=2, max_length=100)
    sample_size: int = Field(default=6, ge=1, le=500)


def _serialize_run(r: EvaluationRun) -> dict:
    return {
        "id": r.id,
        "dataset_name": r.dataset_name,
        "baseline_name": r.baseline_name,
        "status": r.status,
        "sample_size": r.sample_size,
        "metrics": r.metrics,
        "error_message": r.error_message,
        "created_at": r.created_at.isoformat() if r.created_at else None,
    }


@router.post("/run", response_model=dict, status_code=status.HTTP_201_CREATED)
async def trigger_evaluation_run(
    req: EvaluationRunRequest,
    db: DbDep,
    current_user: CurrentUserDep,
) -> Any:
    """Execute a reproducible benchmark evaluation run and persist metrics."""
    run = EvaluationRun(
        dataset_name=req.dataset_name,
        baseline_name=req.baseline_name,
        status="running",
        sample_size=req.sample_size,
    )
    db.add(run)
    await db.flush()

    try:
        metrics = await run_comparative_evaluation(
            baseline_name=req.baseline_name,
            dataset_name=req.dataset_name,
            sample_size=req.sample_size,
        )
        run.status = "completed"
        run.metrics = metrics
        run.sample_size = metrics.get("num_samples", req.sample_size)
    except Exception as exc:
        run.status = "failed"
        run.error_message = str(exc)

    await db.commit()
    await db.refresh(run)
    return _serialize_run(run)


@router.get("", response_model=List[dict])
async def list_evaluations(
    db: DbDep,
    current_user: CurrentUserDep,
) -> Any:
    """List historical evaluation runs across baselines (DocVQA, ChartQA, MMLongBench)."""
    stmt = select(EvaluationRun).order_by(desc(EvaluationRun.created_at)).limit(50)
    runs = (await db.execute(stmt)).scalars().all()
    return [_serialize_run(r) for r in runs]


@router.get("/{run_id}", response_model=dict)
async def get_evaluation_run(
    run_id: str,
    db: DbDep,
    current_user: CurrentUserDep,
) -> Any:
    """Retrieve metrics for a specific evaluation run."""
    run = (await db.execute(select(EvaluationRun).where(EvaluationRun.id == run_id))).scalar_one_or_none()
    if not run:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Evaluation run not found.",
        )
    return _serialize_run(run)
