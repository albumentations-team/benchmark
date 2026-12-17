"""Every environment lock must be built for the Python that the VMs install."""

from pathlib import Path

import pytest

from augbench.run_config import load_gcp_config

_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", ["lock.txt", "pillow-allsimd.lock.txt"])
def test_lock_records_the_vm_python_version(name: str) -> None:
    version = load_gcp_config(_ROOT / "configs/cloud/gcp-l4.yaml").python_version
    lock = (_ROOT / "environments/rgb" / name).read_text()

    assert f"--python-version {version} " in lock
