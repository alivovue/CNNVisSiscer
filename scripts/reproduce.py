"""Execute the standalone notebook in a fresh kernel and optionally build the report."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", action="store_true", help="Compile and copy the submission PDF after execution")
    args = parser.parse_args()
    import nbformat
    from nbclient import NotebookClient
    from jupyter_client import AsyncKernelManager

    root = Path(__file__).resolve().parents[1]
    path = root / "docs" / "CNNVis.ipynb"
    notebook = nbformat.read(path, as_version=4)
    # An explicit interpreter avoids silently running a system Python kernel.
    manager = AsyncKernelManager(kernel_name="python3")
    manager.kernel_spec.argv = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
    with tempfile.TemporaryDirectory(prefix="cnnvis-jupyter-") as temporary:
        environment = os.environ.copy()
        environment.update(IPYTHONDIR=temporary, JUPYTER_RUNTIME_DIR=temporary, MPLCONFIGDIR=temporary)
        def completed(cell, cell_index, **_):
            if cell.cell_type == "code":
                print(f"Completed code cell {cell_index}", flush=True)

        client = NotebookClient(notebook, km=manager, timeout=1800, startup_timeout=60,
                                on_cell_executed=completed, resources={"metadata": {"path": str(root)}})
        print("Executing all notebook cells in a fresh kernel...", flush=True)
        client.execute(cwd=str(root), env=environment, cleanup_kc=True)
    nbformat.validate(notebook)
    # Only replace the saved notebook after every cell succeeds.
    nbformat.write(notebook, path)
    print(f"Saved {path}", flush=True)
    if args.pdf:
        subprocess.run(["latexmk", "-r", "docs/latex/.latexmkrc", "-cd", "docs/latex/LaporanInsight.tex"], cwd=root, check=True)
        shutil.copy2(root / "docs" / "latex" / "LaporanInsight.pdf", root / "docs" / "LaporanInsight.pdf")
        print("Updated docs/LaporanInsight.pdf", flush=True)


if __name__ == "__main__":
    main()
