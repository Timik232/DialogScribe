"""Repackage the upstream GigaAM v4 ``vad.ckpt`` into a tensor-only weight file.

The published checkpoint wraps the ``state_dict`` together with an
``omegaconf.DictConfig``, which ``torch.load(weights_only=True)`` refuses.  The
service image therefore ships a flat ``state_dict`` that the plain-torch
implementation in ``gigaam_transcriber/gigaam_vad.py`` loads strictly.

Usage::

    python tools/gigaam_vad_pack.py ~/.cache/gigaam/vad.ckpt \
        gigaam_transcriber/_weights/gigaam_vad_v4.pt

Safety: the source file is unpickled only after its sha256 matches the pinned
constant (``UPSTREAM_CHECKPOINT_SHA256``), so a tampered or truncated download
never reaches ``torch.load``.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "gigaam_transcriber" / "gigaam_vad.py"


def _load_module():
    # Import by path: the package __init__ pulls service dependencies that this
    # offline tool does not need.
    spec = importlib.util.spec_from_file_location("gigaam_vad_standalone", MODULE_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(source: Path, target: Path) -> int:
    vad = _load_module()
    actual = vad.sha256_file(source)
    if actual != vad.UPSTREAM_CHECKPOINT_SHA256:
        print(f"REFUSED: {source} sha256={actual}, pinned={vad.UPSTREAM_CHECKPOINT_SHA256}")
        return 2
    payload = torch.load(str(source), map_location="cpu", weights_only=False)
    state_dict = payload.get("state_dict") if isinstance(payload, dict) else None
    if not state_dict:
        print("REFUSED: checkpoint has no state_dict")
        return 2
    tensors = {key: value.detach().cpu() for key, value in state_dict.items()}
    model = vad._VadModel()
    model.load_state_dict(tensors, strict=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(tensors, str(target))
    reloaded = vad.load_vad_state_dict(target)
    model.load_state_dict(reloaded, strict=True)
    n_params = sum(value.numel() for value in tensors.values())
    print(
        f"OK tensors={len(tensors)} params={n_params} bytes={target.stat().st_size} "
        f"sha256={vad.sha256_file(target)} -> {target}"
    )
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)
    sys.exit(main(Path(sys.argv[1]).expanduser(), Path(sys.argv[2])))
