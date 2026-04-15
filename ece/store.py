"""
Layer 4 – Hot Store (SQLite)
"""
import json
import sqlite3
from typing import Optional

from .models import ConfidenceRecord, Source, SourceLevel

_SCHEMA = """
CREATE TABLE IF NOT EXISTS confidence_records (
    id                      TEXT PRIMARY KEY,
    claim                   TEXT NOT NULL,
    confidence_score        REAL NOT NULL,
    source_level            INTEGER NOT NULL,
    storage_tier            TEXT DEFAULT 'hot',
    created_at              TEXT,
    last_verified_at        TEXT,
    decay_rate              TEXT DEFAULT 'low',
    access_count            INTEGER DEFAULT 0,
    recent_access_count_30d INTEGER DEFAULT 0,
    dispute_flag            INTEGER DEFAULT 0,
    sources                 TEXT DEFAULT '[]',
    contradictions          TEXT DEFAULT '[]',
    compression_history     TEXT DEFAULT '[]'
)
"""

_COLUMNS = (
    "id", "claim", "confidence_score", "source_level", "storage_tier",
    "created_at", "last_verified_at", "decay_rate", "access_count",
    "recent_access_count_30d", "dispute_flag", "sources",
    "contradictions", "compression_history",
)


class HotStore:
    def __init__(self, db_path: str = "ece_hot.db"):
        self.db_path = db_path
        # :memory: databases are per-connection; keep one alive for the lifetime of this object.
        self._conn: sqlite3.Connection = sqlite3.connect(db_path)
        self._conn.execute(_SCHEMA)
        self._conn.commit()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def save(self, record: ConfidenceRecord) -> None:
        self._conn.execute(
            f"INSERT OR REPLACE INTO confidence_records ({','.join(_COLUMNS)}) "
            f"VALUES ({','.join('?' * len(_COLUMNS))})",
            self._to_row(record),
        )
        self._conn.commit()

    def get_by_id(self, record_id: str) -> Optional[ConfidenceRecord]:
        row = self._conn.execute(
            "SELECT * FROM confidence_records WHERE id = ?", (record_id,)
        ).fetchone()
        return self._from_row(row) if row else None

    def find_similar(self, claim: str, min_overlap: float = 0.35) -> list:
        """Return records whose claim shares enough words with *claim*."""
        claim_words = set(claim.lower().split())
        results = []
        for record in self.get_all():
            row_words = set(record.claim.lower().split())
            overlap = len(claim_words & row_words) / max(len(claim_words), len(row_words), 1)
            if overlap >= min_overlap:
                results.append(record)
        return results

    def get_all(self) -> list:
        rows = self._conn.execute("SELECT * FROM confidence_records").fetchall()
        return [self._from_row(r) for r in rows]

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _to_row(r: ConfidenceRecord) -> tuple:
        return (
            r.id,
            r.claim,
            r.confidence_score,
            int(r.source_level),
            r.storage_tier,
            r.created_at,
            r.last_verified_at,
            r.decay_rate,
            r.access_count,
            r.recent_access_count_30d,
            int(r.dispute_flag),
            json.dumps([s.to_dict() if isinstance(s, Source) else s for s in r.sources]),
            json.dumps(r.contradictions),
            json.dumps(r.compression_history),
        )

    @staticmethod
    def _from_row(row: tuple) -> ConfidenceRecord:
        sources = [Source.from_dict(s) for s in json.loads(row[11])]
        return ConfidenceRecord(
            id=row[0],
            claim=row[1],
            confidence_score=row[2],
            source_level=SourceLevel(row[3]),
            storage_tier=row[4],
            created_at=row[5],
            last_verified_at=row[6],
            decay_rate=row[7],
            access_count=row[8],
            recent_access_count_30d=row[9],
            dispute_flag=bool(row[10]),
            sources=sources,
            contradictions=json.loads(row[12]),
            compression_history=json.loads(row[13]),
        )
