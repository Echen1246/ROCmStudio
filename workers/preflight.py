from __future__ import annotations

import importlib.util
import shutil
import subprocess


def run_preflight() -> dict[str, dict[str, str]]:
    """Probe the environment for everything the backend needs to do real work.

    Status values are: ``pass`` (good to go), ``warning`` (degraded but usable),
    ``fail`` (real-mode runs cannot proceed).
    """
    checks = {
        "gpu": gpu_check(),
        "amd_smi": amd_smi_check(),
        "torch": import_check("torch"),
        "transformers": import_check("transformers"),
        "peft": import_check("peft"),
        "trl": import_check("trl"),
        "docker": command_check("docker", expected_zero=True),
    }
    return checks


def gpu_check() -> dict[str, str]:
    """Return the real GPU situation by actually asking torch.

    ``status=pass`` only when torch can both import AND see at least one
    accelerator. This is what the frontend gates "real mode" on.
    """
    if not importlib.util.find_spec("torch"):
        return {"status": "fail", "message": "torch not installed"}
    try:
        import torch  # local import; backend already loads torch lazily elsewhere
    except Exception as exc:
        return {"status": "fail", "message": f"torch import failed: {exc}"}
    if not torch.cuda.is_available():
        return {
            "status": "warning",
            "message": "torch reports no accelerator; runs will use mock mode.",
        }
    try:
        name = torch.cuda.get_device_name(0) or ""
    except Exception:
        name = ""
    if not name.strip():
        name = _resolve_amd_device_name() or "AMD GPU"
    count = torch.cuda.device_count()
    hip = getattr(torch.version, "hip", None)
    backend = f"ROCm {hip}" if hip else "CUDA"
    return {
        "status": "pass",
        "message": f"{count}x {name} via {backend}",
    }


def _resolve_amd_device_name() -> str | None:
    """Try a couple of AMD tooling fallbacks to get the human-friendly model.

    The ROCm dev wheel often returns an empty string from
    ``torch.cuda.get_device_name`` and the AMD tools sometimes only know the
    raw PCI device id (e.g. ``0x74b5``), so we map a small allow-list of known
    Instinct device ids to their marketing names.
    """
    # PCI device id → marketing name. Cheap lookup that's accurate for the
    # Instinct line we actually care about for ROCm Studio.
    PCI_NAMES = {
        "0x74b5": "MI300X",
        "0x74a1": "MI300X",
        "0x740c": "MI250X",
        "0x740f": "MI210",
        "0x738c": "MI100",
    }

    text = ""
    for cmd in (
        ["amd-smi", "static", "--asic"],
        ["rocm-smi", "--showproductname"],
        ["rocm-smi", "--showallinfo"],
    ):
        if not shutil.which(cmd[0]):
            continue
        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=5
            )
        except Exception:
            continue
        text += "\n" + (result.stdout or "") + "\n" + (result.stderr or "")

    for token in ("MI300X", "MI300A", "MI250X", "MI250", "MI210", "MI100"):
        if token in text:
            return token

    lowered = text.lower()
    for pci_id, name in PCI_NAMES.items():
        if pci_id.lower() in lowered:
            return name

    return None


def amd_smi_check() -> dict[str, str]:
    if not shutil.which("amd-smi"):
        return {"status": "warning", "message": "amd-smi not on PATH"}
    try:
        result = subprocess.run(
            ["amd-smi", "version"], capture_output=True, text=True, timeout=5
        )
        if result.returncode != 0:
            err = (result.stderr or result.stdout).strip().splitlines()
            return {
                "status": "warning",
                "message": err[0] if err else f"amd-smi exit {result.returncode}",
            }
        out = (result.stdout or "").strip().splitlines()
        return {"status": "pass", "message": out[0] if out else "amd-smi available"}
    except Exception as exc:
        return {"status": "warning", "message": str(exc)}


def command_check(command: str, expected_zero: bool = False) -> dict[str, str]:
    if not shutil.which(command):
        return {"status": "warning", "message": f"{command} not found on this machine"}
    try:
        result = subprocess.run(
            [command, "--version"], capture_output=True, text=True, timeout=5
        )
        if expected_zero and result.returncode != 0:
            err = (result.stderr or result.stdout).strip().splitlines()
            return {
                "status": "warning",
                "message": err[0] if err else f"{command} exit {result.returncode}",
            }
        output = (result.stdout or result.stderr).strip().splitlines()
        return {"status": "pass", "message": output[0] if output else f"{command} available"}
    except Exception as exc:
        return {"status": "warning", "message": str(exc)}


def import_check(package: str) -> dict[str, str]:
    if importlib.util.find_spec(package):
        return {"status": "pass", "message": f"{package} import available"}
    return {"status": "warning", "message": f"{package} not installed yet"}
