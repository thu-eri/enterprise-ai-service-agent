import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from src.models import Customer, EnterpriseDataset, Machine, MaintenanceEvent


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT_ROOT / "outputs" / "enterprise.db"
DATA_DIR = PROJECT_ROOT / "data" / "structured"

SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS customers (
        customer_id TEXT PRIMARY KEY NOT NULL,
        name TEXT NOT NULL,
        country TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS machines (
        machine_id TEXT PRIMARY KEY NOT NULL,
        customer_id TEXT NOT NULL,
        model TEXT NOT NULL
            CHECK (model IN ('AX-200', 'HP-400', 'RC-600')),
        installation_date TEXT NOT NULL,
        operating_hours INTEGER NOT NULL
            CHECK (operating_hours >= 0),
        status TEXT NOT NULL
            CHECK (status IN ('operational', 'degraded', 'offline')),
        FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS maintenance_events (
        event_id TEXT PRIMARY KEY NOT NULL,
        machine_id TEXT NOT NULL,
        date TEXT NOT NULL,
        category TEXT NOT NULL
            CHECK (category IN ('preventive', 'corrective', 'inspection')),
        description TEXT NOT NULL,
        FOREIGN KEY (machine_id) REFERENCES machines(machine_id)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_machines_customer
    ON machines(customer_id)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_maintenance_machine_date
    ON maintenance_events(machine_id, date)
    """,
)


@contextmanager
def connect(db_path: Path = DB_PATH, *, read_only: bool = False):
    if read_only:
        uri = db_path.resolve().as_uri() + "?mode=ro"
        connection = sqlite3.connect(uri, uri=True)
    else:
        connection = sqlite3.connect(db_path)

    try:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        yield connection
    finally:
        connection.close()


def load_dataset(data_dir: Path = DATA_DIR) -> EnterpriseDataset:
    names = ("customers", "machines", "maintenance_events")

    records = {
        name: json.loads(
            (data_dir / f"{name}.json").read_text(encoding="utf-8")
        )
        for name in names
    }

    return EnterpriseDataset.model_validate(records)


def initialize_database(
    db_path: Path = DB_PATH,
    data_dir: Path = DATA_DIR,
) -> None:
    dataset = load_dataset(data_dir)
    records = dataset.model_dump(mode="json")

    db_path.parent.mkdir(parents=True, exist_ok=True)

    with connect(db_path) as connection:
        with connection:
            connection.execute("BEGIN")

            for statement in SCHEMA:
                connection.execute(statement)

            connection.executemany(
                """
                INSERT INTO customers (customer_id, name, country)
                VALUES (:customer_id, :name, :country)
                ON CONFLICT(customer_id) DO UPDATE SET
                    name = excluded.name,
                    country = excluded.country
                """,
                records["customers"],
            )

            connection.executemany(
                """
                INSERT INTO machines (
                    machine_id, customer_id, model,
                    installation_date, operating_hours, status
                )
                VALUES (
                    :machine_id, :customer_id, :model,
                    :installation_date, :operating_hours, :status
                )
                ON CONFLICT(machine_id) DO UPDATE SET
                    customer_id = excluded.customer_id,
                    model = excluded.model,
                    installation_date = excluded.installation_date,
                    operating_hours = excluded.operating_hours,
                    status = excluded.status
                """,
                records["machines"],
            )

            connection.executemany(
                """
                INSERT INTO maintenance_events (
                    event_id, machine_id, date, category, description
                )
                VALUES (
                    :event_id, :machine_id, :date,
                    :category, :description
                )
                ON CONFLICT(event_id) DO UPDATE SET
                    machine_id = excluded.machine_id,
                    date = excluded.date,
                    category = excluded.category,
                    description = excluded.description
                """,
                records["maintenance_events"],
            )

    print(f"Database: {db_path}")
    print(f"Customers imported: {len(dataset.customers)}")
    print(f"Machines imported: {len(dataset.machines)}")
    print(f"Maintenance events imported: {len(dataset.maintenance_events)}")


def list_machines(
    db_path: Path = DB_PATH,
    customer_id: str | None = None,
) -> list[Machine]:
    query = "SELECT * FROM machines"
    parameters = ()

    if customer_id is not None:
        query += " WHERE customer_id = ?"
        parameters = (customer_id,)

    query += " ORDER BY machine_id"

    with connect(db_path, read_only=True) as connection:
        rows = connection.execute(query, parameters).fetchall()

    return [Machine.model_validate(dict(row)) for row in rows]


def get_machine(
    machine_id: str,
    db_path: Path = DB_PATH,
) -> Machine | None:
    with connect(db_path, read_only=True) as connection:
        row = connection.execute(
            "SELECT * FROM machines WHERE machine_id = ?",
            (machine_id,),
        ).fetchone()

    return Machine.model_validate(dict(row)) if row else None


def get_customer(
    customer_id: str,
    db_path: Path = DB_PATH,
) -> Customer | None:
    with connect(db_path, read_only=True) as connection:
        row = connection.execute(
            "SELECT * FROM customers WHERE customer_id = ?",
            (customer_id,),
        ).fetchone()

    return Customer.model_validate(dict(row)) if row else None


def get_maintenance_history(
    machine_id: str,
    db_path: Path = DB_PATH,
) -> list[MaintenanceEvent] | None:
    with connect(db_path, read_only=True) as connection:
        machine = connection.execute(
            "SELECT machine_id FROM machines WHERE machine_id = ?",
            (machine_id,),
        ).fetchone()

        if machine is None:
            return None

        rows = connection.execute(
            """
            SELECT *
            FROM maintenance_events
            WHERE machine_id = ?
            ORDER BY date DESC, event_id
            """,
            (machine_id,),
        ).fetchall()

    return [
        MaintenanceEvent.model_validate(dict(row))
        for row in rows
    ]


if __name__ == "__main__":
    initialize_database()