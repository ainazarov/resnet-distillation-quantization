"""Merge the already verified Python predictions for the four unchanged exports."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    sources = {}
    manifests = {}
    for variant in ("main", "control", "precision"):
        directory = HERE / f"app/src/{variant}/assets"
        data = json.loads((directory / "reference.json").read_text(encoding="utf-8-sig"))
        manifests[variant] = data
        sources[variant] = {row["id"]: row for row in data["photos"]}
    roles = {"teacher": "main", "plain": "control", "distilled": "main", "resnet18_int8": "precision"}
    hashes = {}
    export = json.loads((HERE.parent / "results/android/export.json").read_text(encoding="utf-8-sig"))
    for role, variant in roles.items():
        model = HERE / f"app/src/{variant}/assets/models/{role}.pte"
        hashes[role] = hashlib.sha256(model.read_bytes()).hexdigest()
        expected = (export["models"][role]["pte_sha256"] if variant == "main"
                    else manifests[variant]["pte_sha256"][role])
        if hashes[role] != expected:
            raise ValueError(f"{role}: export differs from the verified reference; regenerate the reference first")
    rows = []
    for key, photo in sources["main"].items():
        row = {name: photo[name] for name in ("id", "asset", "sha256")}
        for role, variant in roles.items():
            other = sources[variant][key]
            assert other["sha256"] == photo["sha256"] and other["asset"] == photo["asset"]
            row[role] = other[role]
        rows.append(row)
    output = HERE / "app/src/hw2/assets/reference.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"pte_sha256": hashes, "photos": rows}, indent=2) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
