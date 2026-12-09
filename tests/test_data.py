import json

import pytest
from pydantic import ValidationError

from src.generate_data import build_dataset, generate_data
from src.models import EnterpriseDataset, Machine


def test_dataset_sizes():
    dataset = build_dataset()

    assert len(dataset.customers) == 3
    assert len(dataset.machines) == 6
    assert len(dataset.maintenance_events) == 12


def test_negative_operating_hours_are_rejected():
    machine = build_dataset().machines[0].model_dump()
    machine["operating_hours"] = -100

    with pytest.raises(ValidationError):
        Machine.model_validate(machine)


def test_unknown_customer_is_rejected():
    data = build_dataset().model_dump()
    data["machines"][0]["customer_id"] = "UNKNOWN"

    with pytest.raises(ValidationError, match="Unknown customer"):
        EnterpriseDataset.model_validate(data)


def test_unknown_machine_is_rejected():
    data = build_dataset().model_dump()
    data["maintenance_events"][0]["machine_id"] = "UNKNOWN"

    with pytest.raises(ValidationError, match="Unknown machine"):
        EnterpriseDataset.model_validate(data)


def test_duplicate_machine_id_is_rejected():
    data = build_dataset().model_dump()
    data["machines"].append(data["machines"][0].copy())

    with pytest.raises(ValidationError, match="Duplicate machine IDs"):
        EnterpriseDataset.model_validate(data)


def test_maintenance_before_installation_is_rejected():
    data = build_dataset().model_dump()
    data["maintenance_events"][0]["date"] = "2000-01-01"

    with pytest.raises(ValidationError, match="Maintenance predates installation"):
        EnterpriseDataset.model_validate(data)


def test_generated_files(tmp_path):
    generate_data(tmp_path)

    structured_dir = tmp_path / "structured"
    manuals_dir = tmp_path / "manuals"

    assert len(list(structured_dir.glob("*.json"))) == 3
    assert len(list(manuals_dir.glob("*.md"))) == 3

    data = {
        path.stem: json.loads(path.read_text(encoding="utf-8"))
        for path in structured_dir.glob("*.json")
    }

    assert EnterpriseDataset.model_validate(data) == build_dataset()


def test_manuals_contain_model_specific_error_codes(tmp_path):
    generate_data(tmp_path)

    ax_manual = (tmp_path / "manuals" / "AX-200.md").read_text(
        encoding="utf-8"
    )
    hp_manual = (tmp_path / "manuals" / "HP-400.md").read_text(
        encoding="utf-8"
    )

    assert "E104 - Spindle Overtemperature" in ax_manual
    assert "E104 - Hydraulic Pressure Deviation" in hp_manual


def test_data_generation_is_reproducible(tmp_path):
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"

    generate_data(first_dir)
    generate_data(second_dir)

    first_files = {
        path.relative_to(first_dir): path.read_bytes()
        for path in first_dir.rglob("*")
        if path.is_file()
    }

    second_files = {
        path.relative_to(second_dir): path.read_bytes()
        for path in second_dir.rglob("*")
        if path.is_file()
    }

    assert first_files == second_files