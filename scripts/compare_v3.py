"""Compare the current run to a second offline run without selecting any weights."""

import argparse
import json
from pathlib import Path

import numpy as np
from springbok_v3 import OUT, read, sha, write


def compare(previous):
    if previous.resolve() == OUT.resolve():
        raise ValueError("Pass a separate evidence directory")
    records = []
    for path in (previous, OUT):
        train, model, replay = [
            json.loads((path / f"{name}.json").read_text()) for name in ("training", "model", "evaluation")
        ]
        assert model["sha"] == replay["model"] and sha(path / "predictions.npz") == replay["predictions"]
        records.append(
            {
                "device": train["device"],
                "seed": train["seed"],
                "fit_seconds": train["seconds"],
                "train_script_sha": train["train_code"],
                "train_windows_sha": train["windows"],
                "heads": {k: v["sha"] for k, v in train["modes"].items()},
                "selected": train["selected"],
                "model_sha": model["sha"],
                "predictions_sha": replay["predictions"],
            }
        )
    with np.load(previous / "predictions.npz") as a, np.load(OUT / "predictions.npz") as b:
        assert set(a.files) == set(b.files)
        for key in ("names", "frame_ids", "truth", "action_truth"):
            np.testing.assert_array_equal(a[key], b[key])
        diff = {k: float(np.abs(a[k] - b[k]).max()) for k in a.files if k.startswith("v3_")}
    same = {
        k: records[0][k] == records[1][k]
        for k in ("seed", "train_windows_sha", "heads", "selected", "model_sha", "predictions_sha")
    }
    assert records[1]["model_sha"] == read("checks.json")["model"]
    write("repeat.json", {"runs": records, "equal": same, "v3_max_abs": diff})
    print(same, diff)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("previous", type=Path)
    compare(ap.parse_args().previous)
