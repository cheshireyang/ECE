"""
ECE Core Data Models
"""
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional
import uuid
from datetime import datetime, timezone


class SourceLevel(IntEnum):
    L1 = 1  # 实践验证
    L2 = 2  # 学术论文
    L3 = 3  # 书籍/文档
    L4 = 4  # 网页/论坛
    L5 = 5  # 模型参数


SOURCE_LEVEL_WEIGHTS: dict[SourceLevel, float] = {
    SourceLevel.L1: 1.00,
    SourceLevel.L2: 0.85,
    SourceLevel.L3: 0.70,
    SourceLevel.L4: 0.45,
    SourceLevel.L5: 0.30,
}

SOURCE_LEVEL_LABELS: dict[SourceLevel, str] = {
    SourceLevel.L1: "实践验证",
    SourceLevel.L2: "学术论文",
    SourceLevel.L3: "书籍/文档",
    SourceLevel.L4: "网页/论坛",
    SourceLevel.L5: "模型参数",
}

VERIFICATION_THRESHOLD = 0.65


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class Source:
    level: SourceLevel
    url: Optional[str] = None
    type: Optional[str] = None      # code_execution / api_call / llm_verification / ...
    result: Optional[str] = None
    verified_at: str = field(default_factory=_utcnow)

    def to_dict(self) -> dict:
        return {
            "level": int(self.level),
            "url": self.url,
            "type": self.type,
            "result": self.result,
            "verified_at": self.verified_at,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Source":
        return cls(
            level=SourceLevel(d.get("level", 5)),
            url=d.get("url"),
            type=d.get("type"),
            result=d.get("result"),
            verified_at=d.get("verified_at", _utcnow()),
        )


@dataclass
class ConflictView:
    claim: str
    source: str


@dataclass
class Dispute:
    flag: bool = False
    view_a: Optional[ConflictView] = None
    view_b: Optional[ConflictView] = None


@dataclass
class ConfidenceRecord:
    claim: str
    confidence_score: float
    source_level: SourceLevel
    sources: list = field(default_factory=list)          # list[Source]
    id: str = field(default_factory=lambda: f"cr_{uuid.uuid4().hex[:8]}")
    storage_tier: str = "hot"
    created_at: str = field(default_factory=_utcnow)
    last_verified_at: Optional[str] = None
    decay_rate: str = "low"                              # high / medium / low / none
    access_count: int = 0
    recent_access_count_30d: int = 0
    dispute_flag: bool = False
    contradictions: list = field(default_factory=list)
    compression_history: list = field(default_factory=list)


@dataclass
class ConfidenceOutput:
    score: float
    level: str              # "L1" – "L5"
    label: str
    verified_sources: list = field(default_factory=list)
    last_verified: Optional[str] = None


@dataclass
class EngineOutput:
    answer: str
    confidence: ConfidenceOutput
    dispute: Optional[Dispute] = None
    caveat: Optional[str] = None
    record_id: Optional[str] = None
    reasoning: Optional[str] = None
