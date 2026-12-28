"""Post-hoc diagnostics, separate from model prediction, training and selection."""

import numpy as np
from segment import TIMES
from springbok_v3 import OUT, read, sha, write


def diagnostics(plan, truth):
    time = np.arange(1, 51) / 10
    right = np.searchsorted(TIMES, time)
    alpha = ((time - TIMES[right - 1]) / (TIMES[right] - TIMES[right - 1]))[:, None]

    def xy(x):
        return x[:, right - 1, :2] * (1 - alpha) + x[:, right, :2] * alpha

    diff = xy(plan) - xy(truth)
    ade = np.linalg.norm(diff, axis=-1).mean(1)
    speed_error = plan[:, 0, 3] - truth[:, 0, 3]
    # Use a label only to diagnose how much of the error may be a linear speed bias.
    corrected = diff.copy()
    corrected[:, :, 0] -= speed_error[:, None] * time
    return {
        "ade5_m": float(ade.mean()),
        "mae_xy_m": abs(diff).mean((0, 1)).tolist(),
        "end_mae_xy_m": abs(diff[:, -1]).mean(0).tolist(),
        "ade_after_true_speed_linear_adjustment_m": float(np.linalg.norm(corrected, axis=-1).mean()),
        "speed_over_2_ade_share": float(ade[abs(speed_error) > 2].sum() / ade.sum()),
    }


if __name__ == "__main__":
    path = OUT / "predictions.npz"
    report = read("evaluation.json")
    assert sha(path) == report["predictions"]
    with np.load(path) as z:
        result = {m: diagnostics(z[m + "_plan"], z["truth"]) for m in ("old", "v3")}
    for key, row in result.items():
        np.testing.assert_allclose(row["ade5_m"], report["scores"][key]["ade5_m"], atol=1e-6)
    write("diagnostics.json", result)
    print(result)
