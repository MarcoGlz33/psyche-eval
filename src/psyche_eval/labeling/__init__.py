"""Two-judge AI labeling with a blinded human check of disagreements and a random sample."""
from typing import Any, Dict, List

from pydantic import BaseModel, ConfigDict, Field, model_validator


class LabelingSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    judges: List[str] = Field(..., min_length=2, max_length=2)
    max_concurrent: int = Field(3, ge=1)
    max_tokens: int = Field(800, ge=64)
    max_attempts: int = Field(2, ge=1, le=5)
    audit_fraction: float = Field(0.2, gt=0, le=1)
    seed: int = 7


class LabelingConfig(BaseModel):
    """YAML: ``provider_config`` (Azure deployments) plus a ``labeling`` block."""
    model_config = ConfigDict(extra="ignore")
    provider_config: Dict[str, Any]
    labeling: LabelingSettings

    @model_validator(mode="after")
    def judges_are_distinct_deployments(self):
        deployments = self.provider_config.get("deployments", {})
        a, b = self.labeling.judges
        if a == b:
            raise ValueError("The two judges must be different deployments")
        for name in (a, b):
            if name not in deployments:
                raise ValueError(f"Judge {name} has no entry in provider_config.deployments")
        if deployments[a].get("deployment_name") == deployments[b].get("deployment_name"):
            raise ValueError("The two judges point at the same Azure deployment")
        return self
