import hmac
import os
from pathlib import Path

from fastapi import APIRouter, Header, HTTPException

from src.services import tickets


def require_approval_key(
    provided_key: str | None,
) -> None:
    expected_key = os.getenv("SERVICE_APPROVAL_KEY")

    if not expected_key:
        raise HTTPException(
            status_code=503,
            detail="Approval service is not configured",
        )

    if not provided_key or not hmac.compare_digest(
        provided_key.encode("utf-8"),
        expected_key.encode("utf-8"),
    ):
        raise HTTPException(
            status_code=403,
            detail="Approval authorization required",
        )


def create_ticket_router(db_path: Path) -> APIRouter:
    router = APIRouter(tags=["Service Management"])

    @router.post(
        "/ticket-drafts",
        response_model=tickets.TicketDraft,
        status_code=201,
        summary="Create a service ticket draft",
    )
    def create_draft(
        request: tickets.TicketRequest,
    ) -> tickets.TicketDraft:
        try:
            return tickets.create_draft(request, db_path)

        except tickets.RecordNotFound as exc:
            raise HTTPException(
                status_code=404,
                detail=str(exc),
            ) from exc

    @router.get(
        "/ticket-drafts/{draft_id}",
        response_model=tickets.TicketDraft,
        summary="Retrieve a ticket draft for review",
    )
    def get_draft(draft_id: str) -> tickets.TicketDraft:
        try:
            return tickets.get_draft(draft_id, db_path)

        except tickets.RecordNotFound as exc:
            raise HTTPException(
                status_code=404,
                detail=str(exc),
            ) from exc

    @router.post(
        "/ticket-drafts/{draft_id}/decision",
        response_model=tickets.TicketDraft,
        summary="Approve or reject a service ticket draft",
    )
    def decide_draft(
        draft_id: str,
        request: tickets.ApprovalRequest,
        x_approval_key: str | None = Header(default=None),
    ) -> tickets.TicketDraft:
        require_approval_key(x_approval_key)

        try:
            return tickets.decide_draft(
                draft_id,
                request.decision,
                db_path,
            )

        except tickets.RecordNotFound as exc:
            raise HTTPException(
                status_code=404,
                detail=str(exc),
            ) from exc

        except tickets.InvalidTransition as exc:
            raise HTTPException(
                status_code=409,
                detail=str(exc),
            ) from exc

    @router.get(
        "/tickets/{ticket_id}",
        response_model=tickets.ServiceTicket,
        summary="Retrieve an approved service ticket",
    )
    def get_ticket(ticket_id: str) -> tickets.ServiceTicket:
        try:
            return tickets.get_ticket(ticket_id, db_path)

        except tickets.RecordNotFound as exc:
            raise HTTPException(
                status_code=404,
                detail=str(exc),
            ) from exc

    return router