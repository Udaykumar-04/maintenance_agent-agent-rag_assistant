"""Strict data models. Nothing reaches the database without passing these."""
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class Category(str, Enum):
    ELECTRICAL = "Electrical"
    MECHANICAL = "Mechanical"
    SENSOR = "Sensor"
    UNKNOWN = "Unknown"


class Priority(str, Enum):
    LOW = "Low"
    MEDIUM = "Medium"
    HIGH = "High"


class Classification(BaseModel):
    """What the LLM is allowed to return. Extra or missing fields are rejected."""
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    category: Category
    priority: Priority
    reason: str = Field(min_length=3, max_length=500)


class ComplaintResult(Classification):
    """The final structured output of the agent."""
    id: int | None = None
    complaint: str
    needs_review: bool = False
    engine: str
    created_at: str | None = None
