"""Day 2 - Pydantic models: the API contract and the shape we demand from the LLM."""
from __future__ import annotations

from typing import Annotated, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

Skill = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=40)]


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    repo_url: str = Field(max_length=200, description="https://github.com/owner/repo")
    question: str = Field(min_length=3, max_length=500)
    skills: list[Skill] = Field(default_factory=list, max_length=10,
                                description="e.g. ['python', 'pandas'] - used to match an issue")


class IssueRecommendation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    number: int
    title: str
    url: str
    reason: str


class RepoAnswer(BaseModel):
    """Final, strict API response. Every file and issue in here has been checked server-side."""
    model_config = ConfigDict(extra="forbid")

    answer: str
    cited_files: list[str]
    recommended_issue: Optional[IssueRecommendation]
    files_to_read: list[str]


class IssueSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    number: int
    title: str
    url: str
    labels: list[str]


class LLMAnswer(BaseModel):
    """What we ask the model for. It only returns an issue NUMBER; title/url come from GitHub data."""
    model_config = ConfigDict(extra="ignore")

    answer: str = Field(min_length=1)
    cited_files: list[str] = Field(default_factory=list)
    recommended_issue_number: Optional[int] = None
    recommended_issue_reason: str = ""
    files_to_read: list[str] = Field(default_factory=list)


class PrepareRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    repo_url: str = Field(max_length=200, description="https://github.com/owner/repo")


class RepoStatus(BaseModel):
    """Indexing progress for one repo. stage: queued, cloning, chunking, issues, embedding, ready."""
    model_config = ConfigDict(extra="forbid")

    state: Literal["idle", "building", "ready", "error"]
    stage: str = ""
    error: Optional[str] = None
