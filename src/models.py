from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


MachineModel = Literal["AX-200", "HP-400", "RC-600"]
MachineStatus = Literal["operational", "degraded", "offline"]
MaintenanceCategory = Literal["preventive", "corrective", "inspection"]


class DomainModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Customer(DomainModel):
    customer_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    country: str = Field(min_length=1)


class Machine(DomainModel):
    machine_id: str = Field(min_length=1)
    customer_id: str
    model: MachineModel
    installation_date: date
    operating_hours: int = Field(ge=0)
    status: MachineStatus


class MaintenanceEvent(DomainModel):
    event_id: str = Field(min_length=1)
    machine_id: str
    date: date
    category: MaintenanceCategory
    description: str = Field(min_length=1)


class EnterpriseDataset(DomainModel):
    customers: list[Customer]
    machines: list[Machine]
    maintenance_events: list[MaintenanceEvent]

    @model_validator(mode="after")
    def validate_relationships(self):
        customers = {item.customer_id for item in self.customers}
        machines = {item.machine_id: item for item in self.machines}
        events = {item.event_id for item in self.maintenance_events}

        if len(customers) != len(self.customers):
            raise ValueError("Duplicate customer IDs")

        if len(machines) != len(self.machines):
            raise ValueError("Duplicate machine IDs")

        if len(events) != len(self.maintenance_events):
            raise ValueError("Duplicate maintenance event IDs")

        for machine in self.machines:
            if machine.customer_id not in customers:
                raise ValueError(
                    f"Unknown customer: {machine.customer_id}"
                )

        for event in self.maintenance_events:
            if event.machine_id not in machines:
                raise ValueError(
                    f"Unknown machine: {event.machine_id}"
                )

            if event.date < machines[event.machine_id].installation_date:
                raise ValueError(
                    f"Maintenance predates installation: {event.event_id}"
                )

        return self