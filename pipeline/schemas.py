from pydantic import BaseModel, Field


class DriftConfig(BaseModel):
    p_value_threshold: float = Field(0.01, gt=0, lt=1)
    drift_share_threshold: float = Field(0.3, gt=0, le=1)
    min_rows: int = Field(500, gt=0)


class DriftResult(BaseModel):
    n_features: int
    drifted_features: list[str]
    drift_share: float
    drift_detected: bool
    report_path: str | None = None


class RetrainResult(BaseModel):
    new_run_id: str
    challenger_pr_auc: float
    champion_pr_auc: float
    promoted: bool
    new_version: str | None = None
