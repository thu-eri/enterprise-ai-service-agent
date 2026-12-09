import logging
import sqlite3
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from src import database
from src.api.rag import router as rag_router
from src.api.tickets import create_ticket_router
from src.models import Customer, Machine, MaintenanceEvent


logger = logging.getLogger(__name__)


class HealthResponse(BaseModel):
    status: Literal["ok"]
    service: str
    version: str


def create_app(db_path: Path = database.DB_PATH) -> FastAPI:
    app = FastAPI(
        title="Enterprise AI Service Agent",
        description="Backend API for an agentic technical customer service application.",
        version="0.1.0",
    )

    @app.exception_handler(sqlite3.OperationalError)
    async def handle_database_error(
        request: Request,
        exc: sqlite3.OperationalError,
    ) -> JSONResponse:
        logger.error("Database operation failed: %s", exc)

        return JSONResponse(
            status_code=503,
            content={"detail": "Database temporarily unavailable"},
        )

    @app.get(
        "/health",
        response_model=HealthResponse,
        tags=["System"],
    )
    def health_check() -> HealthResponse:
        return HealthResponse(
            status="ok",
            service="enterprise-ai-service-agent",
            version=app.version,
        )

    @app.get(
        "/machines",
        response_model=list[Machine],
        tags=["Machines"],
        summary="List registered machines",
    )
    def list_machines(
        customer_id: str | None = None,
    ) -> list[Machine]:
        return database.list_machines(
            db_path=db_path,
            customer_id=customer_id,
        )

    @app.get(
        "/machines/{machine_id}",
        response_model=Machine,
        tags=["Machines"],
        summary="Retrieve a machine by its serial number",
    )
    def get_machine(machine_id: str) -> Machine:
        machine = database.get_machine(machine_id, db_path)

        if machine is None:
            raise HTTPException(
                status_code=404,
                detail=f"Machine not found: {machine_id}",
            )

        return machine

    @app.get(
        "/machines/{machine_id}/maintenance",
        response_model=list[MaintenanceEvent],
        tags=["Maintenance"],
        summary="Retrieve maintenance history for a machine",
    )
    def get_maintenance_history(
        machine_id: str,
    ) -> list[MaintenanceEvent]:
        events = database.get_maintenance_history(
            machine_id,
            db_path,
        )

        if events is None:
            raise HTTPException(
                status_code=404,
                detail=f"Machine not found: {machine_id}",
            )

        return events

    @app.get(
        "/customers/{customer_id}",
        response_model=Customer,
        tags=["Customers"],
        summary="Retrieve customer information",
    )
    def get_customer(customer_id: str) -> Customer:
        customer = database.get_customer(
            customer_id,
            db_path,
        )

        if customer is None:
            raise HTTPException(
                status_code=404,
                detail=f"Customer not found: {customer_id}",
            )

        return customer

    app.include_router(rag_router)
    app.include_router(create_ticket_router(db_path))

    return app


app = create_app()