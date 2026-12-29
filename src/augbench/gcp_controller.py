"""GCE fleet controller for a frozen image run."""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import count, islice
from typing import TYPE_CHECKING, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from augbench.cloud.gcp.instance_monitor import InstanceCommandRunner, delete_instance
from augbench.cloud.gcp.provisioning import (
    GcpProvisioningAttempt,
    GcpVmSpec,
    discover_accelerator_zones,
    list_labeled_instances,
    provision_first_available,
)
from augbench.job_claims import release_stale_claims
from augbench.remote_results import completed_cell_ids, pending_cells

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from augbench.guest_request import GuestRequest
    from augbench.run_config import GcpRunConfig
    from augbench.run_records import CellKey


class GcpControllerStore(Protocol):
    def create_if_absent(self, key: str, payload: bytes) -> bool: ...

    def read(self, key: str) -> bytes: ...

    def list_keys(self, prefix: str) -> tuple[str, ...]: ...

    def delete(self, key: str) -> None: ...


@dataclass(frozen=True)
class GcpStartRequest:
    cloud: GcpRunConfig
    request: GuestRequest
    cells: tuple[CellKey, ...]
    startup_script: Path


@dataclass(frozen=True)
class GcpControllerDependencies:
    remote: GcpControllerStore
    executable: str = "gcloud"
    runner: InstanceCommandRunner | None = None
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep


class LaunchedInstance(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    zone: str


class GcpLaunch(BaseModel):
    """The controller's short, actionable state after one invocation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: Literal["complete", "active", "launched"]
    run_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    pending_cell_ids: tuple[str, ...]
    instances: tuple[LaunchedInstance, ...] = ()
    shortfall: int = 0


def start_or_resume(
    *,
    start: GcpStartRequest,
    dependencies: GcpControllerDependencies,
) -> GcpLaunch:
    """Publish immutable input, reuse valid cells, then top the fleet up to its VM cap."""
    cloud = start.cloud
    request = start.request
    cells = start.cells
    startup_script = start.startup_script
    remote = dependencies.remote
    executable = dependencies.executable
    command_runner = dependencies.runner or _run
    if request.gcs_base_uri.rstrip("/") != cloud.gcs_base_uri.rstrip("/"):
        raise ValueError("guest request and cloud config use different GCS roots")
    if not startup_script.is_file():
        raise FileNotFoundError(startup_script)
    matrix = tuple(cells)
    _publish_immutable(remote, f"runs/{request.run.run_id}/run.json", _json_bytes(request.run))
    completed = completed_cell_ids(remote=remote, run_id=request.run.run_id, cells=matrix)
    pending = pending_cells(cells=matrix, completed=completed)
    if not pending:
        return GcpLaunch(status="complete", run_id=request.run.run_id, pending_cell_ids=())

    _delete_reclaimable_augbench_instances(cloud=cloud, executable=executable, runner=command_runner)
    label_value = request.run.run_id[:12]
    instances = list_labeled_instances(
        project=cloud.project,
        label_key="augbench-run",
        label_value=label_value,
        executable=executable,
        runner=command_runner,
    )
    active = tuple(instance for instance in instances if instance.active)
    for instance in instances:
        if not instance.active:
            delete_instance(
                project=cloud.project,
                zone=instance.zone,
                instance_name=instance.name,
                executable=executable,
                runner=command_runner,
            )
    release_stale_claims(store=remote, run_id=request.run.run_id, active_instances={i.name for i in active})

    pending_ids = tuple(cell.cell_id for cell in pending)
    running = tuple(LaunchedInstance(name=instance.name, zone=instance.zone) for instance in active)
    jobs = {(cell.implementation, cell.seed) for cell in pending}
    wanted = min(cloud.max_vms, len(jobs)) - len(active)
    if wanted <= 0:
        return GcpLaunch(status="active", run_id=request.run.run_id, pending_cell_ids=pending_ids, instances=running)

    pending_request = request.model_copy(update={"pending_cell_ids": pending_ids})
    request_digest = hashlib.sha256(_json_bytes(pending_request)).hexdigest()
    request_key = f"runs/{request.run.run_id}/requests/{request_digest}.json"
    _publish_immutable(remote, request_key, _json_bytes(pending_request))
    family = request.run.family_config["family"]
    names = _free_instance_names(
        prefix=f"augbench-{family.replace('_', '-')}-{label_value}", taken={i.name for i in active}, how_many=wanted
    )
    zones = (
        discover_accelerator_zones(
            project=cloud.project,
            accelerator=cloud.accelerator,
            machine_type=cloud.machine_type,
            executable=executable,
            runner=command_runner,
        )
        if cloud.zones == "all"
        else cloud.zones
    )

    launched, errors = _provision_fleet(
        fleet=_Fleet(
            cloud=cloud,
            names=names,
            zones=zones,
            startup_script=startup_script,
            request_uri=f"{cloud.gcs_base_uri.rstrip('/')}/{request_key}",
            labels={"augbench": "1", "augbench-run": label_value, "augbench-family": family},
        ),
        dependencies=dependencies,
        runner=command_runner,
    )
    if not launched and not active:
        raise errors[0]
    return GcpLaunch(
        status="launched",
        run_id=request.run.run_id,
        pending_cell_ids=pending_ids,
        instances=(*running, *launched),
        shortfall=len(errors),
    )


@dataclass(frozen=True)
class _Fleet:
    cloud: GcpRunConfig
    names: tuple[str, ...]
    zones: tuple[str, ...]
    startup_script: Path
    request_uri: str
    labels: dict[str, str]


def _provision_fleet(
    *,
    fleet: _Fleet,
    dependencies: GcpControllerDependencies,
    runner: InstanceCommandRunner,
) -> tuple[list[LaunchedInstance], list[Exception]]:
    """Create the VMs concurrently; zones rotate per VM so capacity and quota spread out."""
    cloud = fleet.cloud

    def provision(index: int) -> LaunchedInstance:
        offset = index % len(fleet.zones)
        zone = provision_first_available(
            attempt=GcpProvisioningAttempt(
                zones=(*fleet.zones[offset:], *fleet.zones[:offset]),
                spec_for_zone=lambda candidate: GcpVmSpec(
                    project=cloud.project,
                    zone=candidate,
                    instance_name=fleet.names[index],
                    machine_type=cloud.machine_type,
                    image=cloud.image,
                    boot_disk_size_gib=cloud.boot_disk_size_gib,
                    service_account=cloud.service_account,
                    startup_script=fleet.startup_script,
                    max_run_duration_seconds=cloud.run_deadline_seconds,
                    provisioning_model=cloud.provisioning_model,
                    labels=fleet.labels,
                    metadata={"augbench-request-uri": fleet.request_uri},
                ),
                executable=dependencies.executable,
                runner=runner,
                deadline_seconds=cloud.provisioning_deadline_seconds,
                poll_seconds=30.0,
                clock=dependencies.clock,
                sleep=dependencies.sleep,
            ),
        )
        return LaunchedInstance(name=fleet.names[index], zone=zone)

    launched: list[LaunchedInstance] = []
    errors: list[Exception] = []
    with ThreadPoolExecutor(max_workers=len(fleet.names)) as pool:
        for future in [pool.submit(provision, index) for index in range(len(fleet.names))]:
            try:
                launched.append(future.result())
            except (RuntimeError, TimeoutError) as error:
                errors.append(error)
    return launched, errors


def _free_instance_names(*, prefix: str, taken: set[str], how_many: int) -> tuple[str, ...]:
    candidates = (name for number in count(1) if (name := f"{prefix}-{number:02d}") not in taken)
    return tuple(islice(candidates, how_many))


def _delete_reclaimable_augbench_instances(
    *,
    cloud: GcpRunConfig,
    executable: str,
    runner: InstanceCommandRunner,
) -> None:
    """Free only old terminal augbench disks before requesting a new L4 VM."""
    instances = list_labeled_instances(
        project=cloud.project,
        label_key="augbench",
        label_value="1",
        executable=executable,
        runner=runner,
    )
    for instance in instances:
        if instance.reclaimable:
            delete_instance(
                project=cloud.project,
                zone=instance.zone,
                instance_name=instance.name,
                executable=executable,
                runner=runner,
            )


def _publish_immutable(remote: GcpControllerStore, key: str, payload: bytes) -> None:
    if not remote.create_if_absent(key, payload) and remote.read(key) != payload:
        raise RuntimeError(f"immutable GCS object conflicts at {key}")


def _json_bytes(value: BaseModel) -> bytes:
    return f"{json.dumps(value.model_dump(mode='json'), sort_keys=True, separators=(',', ':'))}\n".encode()


def _run(command: list[str]) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(command, check=False, capture_output=True)  # noqa: S603 - fixed gcloud argument vector.
