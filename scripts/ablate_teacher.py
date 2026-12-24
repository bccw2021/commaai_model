"""Check whether extra optimization alone explains the gain. Never write to the selected weights."""

import json

import torch
from springbok.teacher import CKPT, OUT, SPLIT, load_teacher, report, sha
from train_teacher import data, evaluate, run


def main():
    meta = json.loads((OUT / "evaluation.json").read_text())
    assert sha(CKPT / "best.pt") == meta["sha256"]["motion"]
    epochs = json.loads((OUT / "selection.json").read_text())["epochs"]["motion"]
    control, cfg = run("visual", SPLIT["train"], data(SPLIT["train"]), None, epochs, log_name="visual-equal")
    ds = data(SPLIT["val"])
    equal, _ = evaluate(control, ds, SPLIT["val"])
    net, _ = load_teacher()
    with torch.no_grad():
        # Inference ablation only. Retain the pixel-derived motion branch, replace ConvNeXt features with train means.
        f, y = ds
        f[:, :32, :] = net.fmean
        without, _ = evaluate(net, (f, y), SPLIT["val"])
    report(
        "ablation.json",
        dict(
            epochs=epochs,
            steps=epochs * cfg["steps_per_epoch"],
            equal_visual=equal,
            motion_without_visual_tokens=without,
        ),
    )
    print("matched", equal, "occluded", without)


if __name__ == "__main__":
    main()
