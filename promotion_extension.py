"""Pre-holdout sample extension; frozen models, fresh paired seeds."""

import json
import sys
from pathlib import Path

from promotion_arena import test

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    name = sys.argv[1] if len(sys.argv) > 1 else "B"
    result = test(
        root / f"artifacts/candidate_{name}.onnx",
        root / "artifacts/champion_v0.onnx",
        200,
        14000000,
    )
    (root / f"artifacts/promotion/{name}_extension.json").write_text(json.dumps(result, indent=2))
    print(name, "extension", result["wins"], "/200", flush=True)
