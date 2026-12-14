"""Build the tested CLI on a fresh NVIDIA Colab VM and configure this kernel."""

import json
import os
import subprocess
from pathlib import Path

REV = "d26acb00f531dad6e71196b5336cae51ea53d2e6"


def run(*command, cwd=None):
    subprocess.run(command, cwd=cwd, check=True)


def setup():
    run("nvidia-smi", "--query-gpu=name", "--format=csv")
    if not Path("/usr/lib/x86_64-linux-gnu/libvulkan.so.1").exists():
        run("apt-get", "update", "-q")
        run("apt-get", "install", "-qy", "libvulkan1")
    icd = Path("egl.json").resolve()
    icd.write_text(
        json.dumps(
            {
                "file_format_version": "1.0.0",
                "ICD": {"library_path": "libEGL_nvidia.so.0", "api_version": "1.3.0"},
            }
        )
    )
    os.environ.update(
        VK_DRIVER_FILES=str(icd),
        VK_ICD_FILENAMES=str(icd),
        LD_LIBRARY_PATH="/usr/lib64-nvidia:/usr/lib/x86_64-linux-gnu:"
        + os.environ.get("LD_LIBRARY_PATH", ""),
    )
    if not Path.home().joinpath(".cargo/bin/rustup").exists():
        run("curl", "-fsSL", "https://sh.rustup.rs", "-o", "rustup-init.sh")
        run("sh", "rustup-init.sh", "-y", "--profile", "minimal")
    repo = Path("folo").resolve()
    os.environ["PATH"] = f"{repo}/target/release:{Path.home()}/.cargo/bin:" + os.environ["PATH"]
    if (
        not repo.exists()
        or subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--verify", "HEAD"], check=False, capture_output=True
        ).returncode
    ):
        run("git", "init", "-q", str(repo))
        run("git", "fetch", "--depth=1", "https://github.com/himent12/folo.git", REV, cwd=repo)
        run("git", "checkout", "-q", "--detach", REV, cwd=repo)
    if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip() != REV:
        raise ValueError("Expected a fresh directory or the pinned FOLO checkout")
    os.environ.update(
        CARGO_PROFILE_RELEASE_LTO="off",
        CARGO_PROFILE_RELEASE_CODEGEN_UNITS="16",
        CARGO_PROFILE_RELEASE_DEBUG="0",
    )
    run("cargo", "build", "--locked", "--release", "-p", "folo-cli", cwd=repo)
    run("folo", "doctor", "--tensor-cores")
