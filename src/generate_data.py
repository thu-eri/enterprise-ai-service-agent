import json
from pathlib import Path

from src.models import EnterpriseDataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"


def build_dataset() -> EnterpriseDataset:
    customers = [
        {
            "customer_id": "CUST-001",
            "name": "Northbridge Manufacturing",
            "country": "Germany",
        },
        {
            "customer_id": "CUST-002",
            "name": "Meridian Components",
            "country": "United Kingdom",
        },
        {
            "customer_id": "CUST-003",
            "name": "Summit Industrial Technologies",
            "country": "United States",
        },
    ]

    machine_rows = [
        ("AX200-0042", "CUST-001", "AX-200", "2023-03-15", 8420, "degraded"),
        ("AX200-0043", "CUST-002", "AX-200", "2024-06-10", 4210, "operational"),
        ("HP400-0011", "CUST-001", "HP-400", "2022-09-20", 12400, "degraded"),
        ("HP400-0012", "CUST-003", "HP-400", "2024-02-05", 5100, "operational"),
        ("RC600-0021", "CUST-002", "RC-600", "2023-11-12", 6720, "offline"),
        ("RC600-0022", "CUST-003", "RC-600", "2025-01-18", 2380, "operational"),
    ]

    machine_fields = [
        "machine_id",
        "customer_id",
        "model",
        "installation_date",
        "operating_hours",
        "status",
    ]

    machines = [
        dict(zip(machine_fields, row, strict=True))
        for row in machine_rows
    ]

    maintenance_rows = [
        (
            "MT-001", "AX200-0042", "2026-06-12", "preventive",
            "Spindle cooling system inspected. Coolant replaced.",
        ),
        (
            "MT-002", "AX200-0042", "2026-10-15", "inspection",
            "Restricted coolant flow observed. Filter replacement recommended but not completed.",
        ),
        (
            "MT-003", "AX200-0043", "2026-04-08", "preventive",
            "Routine spindle inspection. No abnormalities found.",
        ),
        (
            "MT-004", "AX200-0043", "2026-09-22", "preventive",
            "Coolant filter replaced. Cooling performance verified.",
        ),
        (
            "MT-005", "HP400-0011", "2026-05-17", "inspection",
            "Hydraulic pressure fluctuations recorded.",
        ),
        (
            "MT-006", "HP400-0011", "2026-11-03", "inspection",
            "Hydraulic fluid contamination suspected. Laboratory analysis pending.",
        ),
        (
            "MT-007", "HP400-0012", "2026-03-11", "preventive",
            "Hydraulic system inspected. Fluid condition acceptable.",
        ),
        (
            "MT-008", "HP400-0012", "2026-08-19", "preventive",
            "Scheduled hydraulic fluid replacement completed.",
        ),
        (
            "MT-009", "RC600-0021", "2026-07-14", "corrective",
            "Intermittent communication fault investigated. No permanent fault isolated.",
        ),
        (
            "MT-010", "RC600-0021", "2026-11-20", "inspection",
            "Repeated encoder feedback interruptions observed. Specialist inspection recommended.",
        ),
        (
            "MT-011", "RC600-0022", "2026-05-09", "preventive",
            "Routine robot cell inspection completed.",
        ),
        (
            "MT-012", "RC600-0022", "2026-10-02", "preventive",
            "Communication diagnostics completed. No faults recorded.",
        ),
    ]

    maintenance_fields = [
        "event_id",
        "machine_id",
        "date",
        "category",
        "description",
    ]

    maintenance_events = [
        dict(zip(maintenance_fields, row, strict=True))
        for row in maintenance_rows
    ]

    return EnterpriseDataset.model_validate(
        {
            "customers": customers,
            "machines": machines,
            "maintenance_events": maintenance_events,
        }
    )


def build_manuals() -> dict[str, str]:
    return {
        "AX-200.md": """# AX-200 Technical Service Manual

Manufacturer: Aureon Industrial Systems
Document ID: MAN-AX-200
Model: AX-200
Revision: 1.0

## E104 - Spindle Overtemperature

Symptoms: Elevated spindle temperature, thermal alarms,
and reduced machining performance.

Possible causes: Restricted coolant flow, contaminated
coolant filters, cooling system malfunction, or temperature
sensor faults.

Recommended action: Stop normal operation in accordance
with site procedures. Request an authorized technician to
inspect the cooling system and review recent maintenance records.

## E207 - Spindle Vibration

Symptoms: Abnormal vibration and reduced machining accuracy.

Possible causes: Tool imbalance, bearing wear, or mechanical
alignment problems.

Recommended action: Suspend affected operations and request
a qualified mechanical inspection.

## E315 - Lubrication Warning

Symptoms: Lubrication alarms or insufficient lubricant indication.

Possible causes: Low lubricant level, monitoring sensor faults,
or lubrication system malfunction.

Recommended action: Request maintenance inspection before
resuming affected operations.
""",
        "HP-400.md": """# HP-400 Technical Service Manual

Manufacturer: Aureon Industrial Systems
Document ID: MAN-HP-400
Model: HP-400
Revision: 1.0

## E104 - Hydraulic Pressure Deviation

Symptoms: Unstable hydraulic pressure and inconsistent
press performance.

Possible causes: Contaminated hydraulic fluid, internal leakage,
pressure sensor faults, or hydraulic pump degradation.

Recommended action: Suspend affected operations according
to site procedures. Request qualified hydraulic system diagnostics
and review the latest fluid condition records.

## E220 - Hydraulic Fluid Overtemperature

Symptoms: Elevated hydraulic fluid temperature and reduced
system efficiency.

Possible causes: Cooling system malfunction, excessive
operating load, or degraded hydraulic fluid.

Recommended action: Request an authorized inspection of
the hydraulic cooling system and operating history.

## E410 - Position Feedback Fault

Symptoms: Inconsistent position readings and interrupted cycles.

Possible causes: Position sensor faults, communication
interruptions, or controller configuration problems.

Recommended action: Keep the affected machine out of
operation until qualified personnel complete diagnostics.
""",
        "RC-600.md": """# RC-600 Technical Service Manual

Manufacturer: Aureon Industrial Systems
Document ID: MAN-RC-600
Model: RC-600
Revision: 1.0

## E501 - Encoder Feedback Loss

Symptoms: Interrupted robot motion, position feedback alarms,
and unavailable automatic operation.

Possible causes: Encoder malfunction, intermittent communication,
or damaged feedback connections.

Recommended action: Keep the robot cell out of automatic
operation and request authorized specialist diagnostics.
Review previous communication and encoder-related maintenance events.

## E502 - Controller Communication Timeout

Symptoms: Communication alarms and interrupted production cycles.

Possible causes: Network communication faults, controller
unavailability, or interface configuration problems.

Recommended action: Request qualified controller and network
diagnostics and review recent system changes.

## E610 - Motor Temperature Warning

Symptoms: Elevated motor temperature and reduced availability.

Possible causes: Excessive operating load, cooling problems,
or temperature monitoring faults.

Recommended action: Suspend affected operations and request
an authorized inspection of the drive system.
""",
    }


def generate_data(data_dir: Path = DATA_DIR) -> None:
    dataset = build_dataset()
    structured_dir = data_dir / "structured"
    manuals_dir = data_dir / "manuals"

    structured_dir.mkdir(parents=True, exist_ok=True)
    manuals_dir.mkdir(parents=True, exist_ok=True)

    for name, records in dataset.model_dump(mode="json").items():
        path = structured_dir / f"{name}.json"
        path.write_text(
            json.dumps(records, indent=2) + "\n",
            encoding="utf-8",
        )

    for filename, content in build_manuals().items():
        (manuals_dir / filename).write_text(
            content,
            encoding="utf-8",
        )

    print(f"Customers: {len(dataset.customers)}")
    print(f"Machines: {len(dataset.machines)}")
    print(f"Maintenance events: {len(dataset.maintenance_events)}")
    print(f"Technical manuals: {len(build_manuals())}")
    print(f"Data directory: {data_dir}")


if __name__ == "__main__":
    generate_data()