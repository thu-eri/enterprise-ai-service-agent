import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from src.database import DB_PATH, connect


Priority = Literal["low", "medium", "high", "critical"]
DraftStatus = Literal["pending", "approved", "rejected"]
Decision = Literal["approve", "reject"]


class TicketRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    machine_id: str = Field(min_length=1, max_length=50)
    summary: str = Field(min_length=5, max_length=200)
    description: str = Field(min_length=10, max_length=5000)
    priority: Priority = "medium"
    source_ids: list[str] = Field(
        default_factory=list,
        max_length=20,
    )


class TicketDraft(TicketRequest):
    draft_id: str
    status: DraftStatus
    created_at: str
    decided_at: str | None = None
    ticket_id: str | None = None


class ApprovalRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: Decision


class ServiceTicket(TicketRequest):
    ticket_id: str
    draft_id: str
    status: Literal["open"]
    created_at: str


class RecordNotFound(Exception):
    pass


class InvalidTransition(Exception):
    pass


SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS ticket_drafts (
        draft_id TEXT PRIMARY KEY NOT NULL,
        machine_id TEXT NOT NULL,
        summary TEXT NOT NULL,
        description TEXT NOT NULL,
        priority TEXT NOT NULL
            CHECK (priority IN ('low', 'medium', 'high', 'critical')),
        source_ids TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'pending'
            CHECK (status IN ('pending', 'approved', 'rejected')),
        created_at TEXT NOT NULL,
        decided_at TEXT,
        FOREIGN KEY (machine_id) REFERENCES machines(machine_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS service_tickets (
        ticket_id TEXT PRIMARY KEY NOT NULL,
        draft_id TEXT UNIQUE NOT NULL,
        status TEXT NOT NULL DEFAULT 'open'
            CHECK (status = 'open'),
        created_at TEXT NOT NULL,
        FOREIGN KEY (draft_id) REFERENCES ticket_drafts(draft_id)
    )
    """,
)


DRAFT_QUERY = """
    SELECT d.*, t.ticket_id
    FROM ticket_drafts d
    LEFT JOIN service_tickets t ON d.draft_id = t.draft_id
    WHERE d.draft_id = ?
"""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def initialize_ticket_tables(
    db_path: Path = DB_PATH,
) -> None:
    if not db_path.is_file():
        raise FileNotFoundError(
            "Initialize the enterprise database first"
        )

    with connect(db_path) as connection:
        with connection:
            connection.execute("BEGIN")

            for statement in SCHEMA:
                connection.execute(statement)


def parse_draft(row) -> TicketDraft:
    data = dict(row)
    data["source_ids"] = json.loads(data["source_ids"])

    return TicketDraft.model_validate(data)


def create_draft(
    request: TicketRequest,
    db_path: Path = DB_PATH,
) -> TicketDraft:
    draft_id = f"DR-{uuid4().hex[:12]}"
    created_at = utc_now()

    with connect(db_path) as connection:
        with connection:
            machine = connection.execute(
                "SELECT machine_id FROM machines WHERE machine_id = ?",
                (request.machine_id,),
            ).fetchone()

            if machine is None:
                raise RecordNotFound(
                    f"Machine not found: {request.machine_id}"
                )

            connection.execute(
                """
                INSERT INTO ticket_drafts (
                    draft_id, machine_id, summary,
                    description, priority, source_ids,
                    status, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, 'pending', ?)
                """,
                (
                    draft_id,
                    request.machine_id,
                    request.summary,
                    request.description,
                    request.priority,
                    json.dumps(request.source_ids),
                    created_at,
                ),
            )

    return get_draft(draft_id, db_path)


def get_draft(
    draft_id: str,
    db_path: Path = DB_PATH,
) -> TicketDraft:
    with connect(db_path, read_only=True) as connection:
        row = connection.execute(
            DRAFT_QUERY,
            (draft_id,),
        ).fetchone()

    if row is None:
        raise RecordNotFound(
            f"Draft not found: {draft_id}"
        )

    return parse_draft(row)


def decide_draft(
    draft_id: str,
    decision: Decision,
    db_path: Path = DB_PATH,
) -> TicketDraft:
    target_status = (
        "approved" if decision == "approve" else "rejected"
    )

    with connect(db_path) as connection:
        with connection:
            connection.execute("BEGIN IMMEDIATE")

            row = connection.execute(
                DRAFT_QUERY,
                (draft_id,),
            ).fetchone()

            if row is None:
                raise RecordNotFound(
                    f"Draft not found: {draft_id}"
                )

            if row["status"] == target_status:
                return parse_draft(row)

            if row["status"] != "pending":
                raise InvalidTransition(
                    f"Draft is already {row['status']}"
                )

            decided_at = utc_now()

            connection.execute(
                """
                UPDATE ticket_drafts
                SET status = ?, decided_at = ?
                WHERE draft_id = ?
                """,
                (target_status, decided_at, draft_id),
            )

            if decision == "approve":
                ticket_id = f"ST-{uuid4().hex[:12]}"

                connection.execute(
                    """
                    INSERT INTO service_tickets (
                        ticket_id, draft_id, status, created_at
                    )
                    VALUES (?, ?, 'open', ?)
                    """,
                    (ticket_id, draft_id, decided_at),
                )

            result = connection.execute(
                DRAFT_QUERY,
                (draft_id,),
            ).fetchone()

            return parse_draft(result)


def get_ticket(
    ticket_id: str,
    db_path: Path = DB_PATH,
) -> ServiceTicket:
    with connect(db_path, read_only=True) as connection:
        row = connection.execute(
            """
            SELECT
                t.ticket_id, t.draft_id,
                t.status, t.created_at,
                d.machine_id, d.summary,
                d.description, d.priority, d.source_ids
            FROM service_tickets t
            JOIN ticket_drafts d ON t.draft_id = d.draft_id
            WHERE t.ticket_id = ?
            """,
            (ticket_id,),
        ).fetchone()

    if row is None:
        raise RecordNotFound(
            f"Ticket not found: {ticket_id}"
        )

    data = dict(row)
    data["source_ids"] = json.loads(data["source_ids"])

    return ServiceTicket.model_validate(data)


if __name__ == "__main__":
    initialize_ticket_tables()
    print(f"Ticket tables initialized: {DB_PATH}")