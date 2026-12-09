import sqlite3

import pytest
from fastapi.testclient import TestClient

from src import database
from src.api.main import create_app
from src.generate_data import generate_data


@pytest.fixture
def db_path(tmp_path):
    data_dir = tmp_path / "data"
    path = tmp_path / "enterprise.db"

    generate_data(data_dir)
    database.initialize_database(path, data_dir / "structured")

    return path


@pytest.fixture
def client(db_path):
    with TestClient(create_app(db_path)) as test_client:
        yield test_client


def test_database_import(db_path):
    expected_counts = {
        "customers": 3,
        "machines": 6,
        "maintenance_events": 12,
    }

    with database.connect(db_path, read_only=True) as connection:
        for table, expected in expected_counts.items():
            count = connection.execute(
                f"SELECT COUNT(*) FROM {table}"
            ).fetchone()[0]

            assert count == expected


def test_repeated_import_does_not_create_duplicates(db_path):
    data_dir = db_path.parent / "data" / "structured"

    database.initialize_database(db_path, data_dir)

    assert len(database.list_machines(db_path)) == 6

    with database.connect(db_path, read_only=True) as connection:
        count = connection.execute(
            "SELECT COUNT(*) FROM maintenance_events"
        ).fetchone()[0]

        assert count == 12


def test_database_rejects_unknown_customer(db_path):
    with database.connect(db_path) as connection:
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                """
                INSERT INTO machines (
                    machine_id, customer_id, model,
                    installation_date, operating_hours, status
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    "TEST-001",
                    "UNKNOWN",
                    "AX-200",
                    "2026-01-01",
                    100,
                    "operational",
                ),
            )


def test_list_machines(client):
    response = client.get("/machines")

    assert response.status_code == 200
    assert len(response.json()) == 6


def test_filter_machines_by_customer(client):
    response = client.get(
        "/machines",
        params={"customer_id": "CUST-001"},
    )

    assert response.status_code == 200

    machines = response.json()

    assert len(machines) == 2
    assert all(
        machine["customer_id"] == "CUST-001"
        for machine in machines
    )


def test_get_machine(client):
    response = client.get("/machines/AX200-0042")

    assert response.status_code == 200

    machine = response.json()

    assert machine["machine_id"] == "AX200-0042"
    assert machine["model"] == "AX-200"
    assert machine["operating_hours"] == 8420
    assert machine["status"] == "degraded"


def test_unknown_machine_returns_404(client):
    response = client.get("/machines/UNKNOWN")

    assert response.status_code == 404
    assert response.json()["detail"] == "Machine not found: UNKNOWN"


def test_maintenance_history_is_sorted_by_date(client):
    response = client.get("/machines/AX200-0042/maintenance")

    assert response.status_code == 200

    events = response.json()

    assert len(events) == 2
    assert events[0]["event_id"] == "MT-002"
    assert events[0]["date"] == "2026-10-15"
    assert events[1]["event_id"] == "MT-001"


def test_unknown_machine_maintenance_returns_404(client):
    response = client.get("/machines/UNKNOWN/maintenance")

    assert response.status_code == 404


def test_get_customer(client):
    response = client.get("/customers/CUST-001")

    assert response.status_code == 200
    assert response.json()["name"] == "Northbridge Manufacturing"


def test_unknown_customer_returns_404(client):
    response = client.get("/customers/UNKNOWN")

    assert response.status_code == 404


def test_sql_injection_input_is_treated_as_data(client):
    response = client.get(
        "/machines",
        params={"customer_id": "' OR 1=1 --"},
    )

    assert response.status_code == 200
    assert response.json() == []

    assert len(client.get("/machines").json()) == 6


def test_missing_database_returns_503(tmp_path):
    missing_database = tmp_path / "missing.db"

    with TestClient(create_app(missing_database)) as client:
        response = client.get("/machines")

    assert response.status_code == 503
    assert not missing_database.exists()