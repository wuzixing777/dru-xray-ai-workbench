import json
import sqlite3
import uuid
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Iterator, List, Literal, Optional, Set

from .schemas import DRUPrediction
from .vlm_reporter import StructuredClinicalReport


class ReviewStatus(str, Enum):
    AUTO_APPROVED = "AUTO_APPROVED"
    PENDING_REVIEW = "PENDING_REVIEW"
    IN_REVIEW = "IN_REVIEW"
    APPROVED = "APPROVED"
    CORRECTED = "CORRECTED"
    REJECTED = "REJECTED"


ALLOWED_TRANSITIONS: Dict[ReviewStatus, Set[ReviewStatus]] = {
    ReviewStatus.AUTO_APPROVED: set(),
    ReviewStatus.PENDING_REVIEW: {ReviewStatus.IN_REVIEW},
    ReviewStatus.IN_REVIEW: {
        ReviewStatus.APPROVED,
        ReviewStatus.CORRECTED,
        ReviewStatus.REJECTED,
    },
    ReviewStatus.APPROVED: set(),
    ReviewStatus.CORRECTED: set(),
    ReviewStatus.REJECTED: set(),
}


class CaseNotFoundError(LookupError):
    pass


class InvalidStateTransitionError(ValueError):
    pass


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ReviewStore:
    """SQLite-backed Human-in-the-Loop clinical review finite state machine."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=10000")
        return conn

    @contextmanager
    def _write_tx(self) -> Iterator[sqlite3.Connection]:
        """Open an immediate write transaction and always close the SQLite handle."""
        conn = sqlite3.connect(str(self.db_path), timeout=10.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA busy_timeout=10000")
            conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.execute("COMMIT")
        except BaseException:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._write_tx() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS review_cases (
                    case_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    status TEXT NOT NULL,
                    needs_review INTEGER NOT NULL,
                    detection_score REAL NOT NULL,
                    bbox_json TEXT NOT NULL,
                    ai_radius_label INTEGER NOT NULL,
                    ai_radius_probs_json TEXT NOT NULL,
                    ai_ulna_label INTEGER NOT NULL,
                    ai_ulna_probs_json TEXT NOT NULL,
                    warnings_json TEXT NOT NULL,
                    report_json TEXT NOT NULL,
                    final_radius_label INTEGER,
                    final_ulna_label INTEGER,
                    roi_image_url TEXT,
                    overlay_image_url TEXT,
                    original_image_url TEXT,
                    ulna_mask_url TEXT,
                    radius_mask_url TEXT,
                    contours_json TEXT,
                    image_meta_json TEXT,
                    reviewer TEXT,
                    review_comment TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            existing_cols = {
                r["name"]
                for r in conn.execute("PRAGMA table_info(review_cases)").fetchall()
            }
            if "roi_image_url" not in existing_cols:
                conn.execute("ALTER TABLE review_cases ADD COLUMN roi_image_url TEXT")
            if "overlay_image_url" not in existing_cols:
                conn.execute("ALTER TABLE review_cases ADD COLUMN overlay_image_url TEXT")
            for col in (
                "original_image_url",
                "ulna_mask_url",
                "radius_mask_url",
                "contours_json",
                "image_meta_json",
            ):
                if col not in existing_cols:
                    conn.execute(f"ALTER TABLE review_cases ADD COLUMN {col} TEXT")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS review_audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    case_id TEXT NOT NULL,
                    from_status TEXT,
                    to_status TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    comment TEXT NOT NULL,
                    detail_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_review_cases_status ON review_cases(status)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_review_audit_case ON review_audit_logs(case_id)"
            )

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "case_id": row["case_id"],
            "filename": row["filename"],
            "status": row["status"],
            "needs_review": bool(row["needs_review"]),
            "detection_score": row["detection_score"],
            "bbox": json.loads(row["bbox_json"]),
            "ai_radius_label": row["ai_radius_label"],
            "ai_radius_probs": json.loads(row["ai_radius_probs_json"]),
            "ai_ulna_label": row["ai_ulna_label"],
            "ai_ulna_probs": json.loads(row["ai_ulna_probs_json"]),
            "warnings": json.loads(row["warnings_json"]),
            "report": json.loads(row["report_json"]),
            "final_radius_label": row["final_radius_label"],
            "final_ulna_label": row["final_ulna_label"],
            "roi_image_url": row["roi_image_url"],
            "overlay_image_url": row["overlay_image_url"],
            "original_image_url": row["original_image_url"],
            "ulna_mask_url": row["ulna_mask_url"],
            "radius_mask_url": row["radius_mask_url"],
            "contours": (
                json.loads(row["contours_json"])
                if row["contours_json"]
                else {"ulna": [], "radius": []}
            ),
            "image_meta": json.loads(row["image_meta_json"]) if row["image_meta_json"] else {},
            "reviewer": row["reviewer"],
            "review_comment": row["review_comment"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    @staticmethod
    def _audit_row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "id": row["id"],
            "case_id": row["case_id"],
            "from_status": row["from_status"],
            "to_status": row["to_status"],
            "actor": row["actor"],
            "comment": row["comment"],
            "detail": json.loads(row["detail_json"]),
            "created_at": row["created_at"],
        }

    def create_case(
        self,
        filename: str,
        prediction: DRUPrediction,
        report: StructuredClinicalReport,
        case_id: Optional[str] = None,
        roi_image_url: Optional[str] = None,
        overlay_image_url: Optional[str] = None,
        original_image_url: Optional[str] = None,
        ulna_mask_url: Optional[str] = None,
        radius_mask_url: Optional[str] = None,
        contours: Optional[Dict[str, Any]] = None,
        image_meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        case_id = case_id or str(uuid.uuid4())
        now = _utc_now_iso()
        initial_status = (
            ReviewStatus.PENDING_REVIEW
            if prediction.needs_review
            else ReviewStatus.AUTO_APPROVED
        )
        final_r = None if prediction.needs_review else prediction.radius_label
        final_u = None if prediction.needs_review else prediction.ulna_label

        with self._write_tx() as conn:
            existing = conn.execute(
                "SELECT * FROM review_cases WHERE case_id = ?", (case_id,)
            ).fetchone()
            if existing is not None:
                return self._row_to_dict(existing)

            conn.execute(
                """
                INSERT INTO review_cases (
                    case_id, filename, status, needs_review, detection_score, bbox_json,
                    ai_radius_label, ai_radius_probs_json, ai_ulna_label, ai_ulna_probs_json,
                    warnings_json, report_json, final_radius_label, final_ulna_label,
                    roi_image_url, overlay_image_url, original_image_url,
                    ulna_mask_url, radius_mask_url, contours_json, image_meta_json,
                    reviewer, review_comment, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    case_id,
                    filename,
                    initial_status.value,
                    1 if prediction.needs_review else 0,
                    prediction.detection_score,
                    json.dumps(prediction.bbox),
                    prediction.radius_label,
                    json.dumps(prediction.radius_probs),
                    prediction.ulna_label,
                    json.dumps(prediction.ulna_probs),
                    json.dumps(prediction.warnings, ensure_ascii=False),
                    report.model_dump_json(),
                    final_r,
                    final_u,
                    roi_image_url,
                    overlay_image_url,
                    original_image_url,
                    ulna_mask_url,
                    radius_mask_url,
                    json.dumps(contours or {"ulna": [], "radius": []}),
                    json.dumps(image_meta or {}),
                    None,
                    None,
                    now,
                    now,
                ),
            )
            conn.execute(
                """
                INSERT INTO review_audit_logs (case_id, from_status, to_status, actor, comment, detail_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    case_id,
                    None,
                    initial_status.value,
                    "system",
                    "Initial triage from DRU CV + report pipeline",
                    json.dumps({"warnings": prediction.warnings}, ensure_ascii=False),
                    now,
                ),
            )
            row = conn.execute(
                "SELECT * FROM review_cases WHERE case_id = ?", (case_id,)
            ).fetchone()
        return self._row_to_dict(row)

    def list_cases(
        self,
        status: Optional[str] = None,
        limit: int = 20,
        offset: int = 0,
    ) -> Dict[str, Any]:
        with closing(self._connect()) as conn:
            if status:
                total = conn.execute(
                    "SELECT COUNT(*) FROM review_cases WHERE status = ?", (status,)
                ).fetchone()[0]
                rows = conn.execute(
                    "SELECT * FROM review_cases WHERE status = ? ORDER BY created_at DESC LIMIT ? OFFSET ?",
                    (status, limit, offset),
                ).fetchall()
            else:
                total = conn.execute("SELECT COUNT(*) FROM review_cases").fetchone()[0]
                rows = conn.execute(
                    "SELECT * FROM review_cases ORDER BY created_at DESC LIMIT ? OFFSET ?",
                    (limit, offset),
                ).fetchall()
        return {
            "total": int(total),
            "items": [self._row_to_dict(r) for r in rows],
        }

    def get_case(self, case_id: str) -> Dict[str, Any]:
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT * FROM review_cases WHERE case_id = ?", (case_id,)
            ).fetchone()
            if row is None:
                raise CaseNotFoundError(f"Review case '{case_id}' not found")
            audits = conn.execute(
                "SELECT * FROM review_audit_logs WHERE case_id = ? ORDER BY id ASC",
                (case_id,),
            ).fetchall()
        data = self._row_to_dict(row)
        data["audit_logs"] = [self._audit_row_to_dict(a) for a in audits]
        return data

    def _validate_transition(
        self, current: ReviewStatus, target: ReviewStatus, case_id: str
    ) -> None:
        if target not in ALLOWED_TRANSITIONS[current]:
            raise InvalidStateTransitionError(
                f"Illegal state transition for case '{case_id}': {current.value} -> {target.value}"
            )

    def claim_case(self, case_id: str, reviewer: str) -> Dict[str, Any]:
        now = _utc_now_iso()
        with self._write_tx() as conn:
            row = conn.execute(
                "SELECT * FROM review_cases WHERE case_id = ?", (case_id,)
            ).fetchone()
            if row is None:
                raise CaseNotFoundError(f"Review case '{case_id}' not found")

            current = ReviewStatus(row["status"])
            target = ReviewStatus.IN_REVIEW
            self._validate_transition(current, target, case_id)

            cur = conn.execute(
                """
                UPDATE review_cases
                SET status = ?, reviewer = ?, updated_at = ?
                WHERE case_id = ? AND status = ?
                """,
                (target.value, reviewer, now, case_id, current.value),
            )
            if cur.rowcount != 1:
                raise InvalidStateTransitionError(
                    f"Concurrent state conflict claiming case '{case_id}'"
                )
            conn.execute(
                """
                INSERT INTO review_audit_logs (case_id, from_status, to_status, actor, comment, detail_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (case_id, current.value, target.value, reviewer, "Claimed for review", "{}", now),
            )
        return self.get_case(case_id)

    def submit_decision(
        self,
        case_id: str,
        action: Literal["APPROVE", "CORRECT", "REJECT"],
        reviewer: str,
        comment: str = "",
        final_radius_label: Optional[int] = None,
        final_ulna_label: Optional[int] = None,
    ) -> Dict[str, Any]:
        action_map = {
            "APPROVE": ReviewStatus.APPROVED,
            "CORRECT": ReviewStatus.CORRECTED,
            "REJECT": ReviewStatus.REJECTED,
        }
        target = action_map[action]
        now = _utc_now_iso()

        with self._write_tx() as conn:
            row = conn.execute(
                "SELECT * FROM review_cases WHERE case_id = ?", (case_id,)
            ).fetchone()
            if row is None:
                raise CaseNotFoundError(f"Review case '{case_id}' not found")

            current = ReviewStatus(row["status"])
            self._validate_transition(current, target, case_id)

            if target == ReviewStatus.APPROVED:
                out_r = row["ai_radius_label"]
                out_u = row["ai_ulna_label"]
            elif target == ReviewStatus.CORRECTED:
                if final_radius_label not in (0, 1) or final_ulna_label not in (0, 1):
                    raise ValueError(
                        "CORRECT action requires final_radius_label and final_ulna_label in {0, 1}"
                    )
                out_r = int(final_radius_label)
                out_u = int(final_ulna_label)
            else:
                out_r = None
                out_u = None

            cur = conn.execute(
                """
                UPDATE review_cases
                SET status = ?, final_radius_label = ?, final_ulna_label = ?,
                    reviewer = ?, review_comment = ?, updated_at = ?
                WHERE case_id = ? AND status = ?
                """,
                (target.value, out_r, out_u, reviewer, comment, now, case_id, current.value),
            )
            if cur.rowcount != 1:
                raise InvalidStateTransitionError(
                    f"Concurrent state conflict submitting decision for case '{case_id}'"
                )
            conn.execute(
                """
                INSERT INTO review_audit_logs (case_id, from_status, to_status, actor, comment, detail_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    case_id,
                    current.value,
                    target.value,
                    reviewer,
                    comment,
                    json.dumps(
                        {
                            "action": action,
                            "final_radius_label": out_r,
                            "final_ulna_label": out_u,
                        }
                    ),
                    now,
                ),
            )
        return self.get_case(case_id)

    def update_case_reeval(
        self,
        case_id: str,
        prediction: DRUPrediction,
        report: StructuredClinicalReport,
        roi_image_url: Optional[str],
        overlay_image_url: Optional[str],
        ulna_mask_url: Optional[str],
        radius_mask_url: Optional[str],
        contours: Optional[Dict[str, Any]],
        image_meta: Optional[Dict[str, Any]],
        actor: str,
        manual_bbox: List[int],
    ) -> Dict[str, Any]:
        now = _utc_now_iso()
        with self._write_tx() as conn:
            row = conn.execute(
                "SELECT * FROM review_cases WHERE case_id = ?", (case_id,)
            ).fetchone()
            if row is None:
                raise CaseNotFoundError(f"Review case '{case_id}' not found")

            current = ReviewStatus(row["status"])
            if current == ReviewStatus.IN_REVIEW:
                next_status = ReviewStatus.IN_REVIEW
            else:
                next_status = (
                    ReviewStatus.PENDING_REVIEW
                    if prediction.needs_review
                    else ReviewStatus.AUTO_APPROVED
                )
            final_r = (
                prediction.radius_label
                if next_status == ReviewStatus.AUTO_APPROVED
                else None
            )
            final_u = (
                prediction.ulna_label
                if next_status == ReviewStatus.AUTO_APPROVED
                else None
            )

            conn.execute(
                """
                UPDATE review_cases
                SET status = ?, needs_review = ?, detection_score = ?, bbox_json = ?,
                    ai_radius_label = ?, ai_radius_probs_json = ?,
                    ai_ulna_label = ?, ai_ulna_probs_json = ?,
                    warnings_json = ?, report_json = ?,
                    final_radius_label = ?, final_ulna_label = ?,
                    roi_image_url = ?, overlay_image_url = ?,
                    ulna_mask_url = ?, radius_mask_url = ?,
                    contours_json = ?, image_meta_json = ?, updated_at = ?
                WHERE case_id = ?
                """,
                (
                    next_status.value,
                    1 if prediction.needs_review else 0,
                    prediction.detection_score,
                    json.dumps(prediction.bbox),
                    prediction.radius_label,
                    json.dumps(prediction.radius_probs),
                    prediction.ulna_label,
                    json.dumps(prediction.ulna_probs),
                    json.dumps(prediction.warnings, ensure_ascii=False),
                    report.model_dump_json(),
                    final_r,
                    final_u,
                    roi_image_url,
                    overlay_image_url,
                    ulna_mask_url,
                    radius_mask_url,
                    json.dumps(contours or {"ulna": [], "radius": []}),
                    json.dumps(image_meta or {}),
                    now,
                    case_id,
                ),
            )
            conn.execute(
                """
                INSERT INTO review_audit_logs (case_id, from_status, to_status, actor, comment, detail_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    case_id,
                    current.value,
                    next_status.value,
                    actor,
                    "Manual ROI re-evaluation",
                    json.dumps(
                        {"manual_bbox": manual_bbox, "warnings": prediction.warnings},
                        ensure_ascii=False,
                    ),
                    now,
                ),
            )
        return self.get_case(case_id)

    def export_feedback(self) -> List[Dict[str, Any]]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM review_cases WHERE status = ? ORDER BY updated_at DESC",
                (ReviewStatus.CORRECTED.value,),
            ).fetchall()
        feedback = []
        for r in rows:
            feedback.append(
                {
                    "case_id": r["case_id"],
                    "filename": r["filename"],
                    "ai_radius_label": r["ai_radius_label"],
                    "ai_ulna_label": r["ai_ulna_label"],
                    "final_radius_label": r["final_radius_label"],
                    "final_ulna_label": r["final_ulna_label"],
                    "ai_radius_probs": json.loads(r["ai_radius_probs_json"]),
                    "ai_ulna_probs": json.loads(r["ai_ulna_probs_json"]),
                    "reviewer": r["reviewer"],
                    "review_comment": r["review_comment"],
                    "updated_at": r["updated_at"],
                }
            )
        return feedback
