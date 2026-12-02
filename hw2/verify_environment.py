"""Check saved models and all 101 mobile inputs in a fresh Python environment."""
import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--mode", choices=("eager", "exports"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    repo = args.repo.resolve()
    sys.path.insert(0, str(repo))
    import torch
    from PIL import Image
    from data_models import build_student, eval_transform, load_teacher

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    assets = repo / "android/app/src/main/assets"
    reference = json.loads((assets / "reference.json").read_text(encoding="utf-8"))
    models, paths, expected_hashes = {}, {}, {}
    packages = ["torch", "torchvision", "pillow", "numpy"]
    if args.mode == "eager":
        paths = {"teacher": repo / "assets/resnet50_food101_best.pt",
                 "distilled": repo / "checkpoints/distilled.pt"}
        expected_hashes = reference["checkpoint_sha256"]
        models["teacher"] = load_teacher(paths["teacher"])
        models["distilled"] = build_student(False)
        models["distilled"].load_state_dict(torch.load(paths["distilled"], weights_only=True, map_location="cpu"))
        for model in models.values():
            model.float().eval().requires_grad_(False)
    else:
        from executorch.runtime import Runtime
        packages.extend(["executorch", "torchao"])
        for variant, roles in [("main", ["teacher", "distilled"]),
                               ("precision", ["resnet18_fp32", "resnet18_int8"])]:
            folder = repo / f"android/app/src/{variant}/assets"
            variant_ref = json.loads((folder / "reference.json").read_text(encoding="utf-8"))
            if variant == "main":
                audit = json.loads((repo / "results/android/export.json").read_text())
                expected_hashes.update({role: audit["models"][role]["pte_sha256"] for role in roles})
            else:
                expected_hashes.update(variant_ref["pte_sha256"])
                precision_photos = {p["id"]: p for p in variant_ref["photos"]}
                for photo in reference["photos"]:
                    for role in roles:
                        photo[role] = precision_photos[photo["id"]][role]
            for role in roles:
                paths[role] = folder / "models" / (role + ".pte")
        runtime = Runtime.get()
        programs = {role: runtime.load_program(path) for role, path in paths.items()}
        methods = {role: program.load_method("forward") for role, program in programs.items()}
        models = {role: method.execute for role, method in methods.items()}

    hashes = {role: digest(path) for role, path in paths.items()}
    assert all(hashes[role] == expected_hashes[role] for role in models)
    transform = eval_transform()
    matches = {role: 0 for role in models}
    with torch.inference_mode():
        for photo in reference["photos"]:
            path = assets / photo["asset"]
            assert digest(path) == photo["sha256"]
            with Image.open(path) as jpeg:
                x = transform(jpeg.convert("RGB")).unsqueeze(0)
            for role, model in models.items():
                logits = model(x) if args.mode == "eager" else model((x,))[0]
                assert logits.shape == (1, 101) and torch.isfinite(logits).all()
                ranked = logits[0].argsort(descending=True, stable=True)[:3].tolist()
                assert ranked == photo[role], (role, photo["id"], ranked, photo[role])
                matches[role] += 1
    assert len(reference["photos"]) == 101
    report = {
        "status": "passed", "utc": datetime.now(timezone.utc).isoformat(), "mode": args.mode,
        "python": platform.python_version(), "platform": platform.platform(),
        "packages": {name: version(name) for name in packages},
        "model_sha256": hashes, "reference_sha256": digest(assets / "reference.json"),
        "photos": len(reference["photos"]), "ordered_top3_matches": matches,
        "intraop_threads": 4, "interop_threads": 1, "batch": 1,
        "purpose": "Compatibility and prediction smoke check. Timing and full-test accuracy are measured separately.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
