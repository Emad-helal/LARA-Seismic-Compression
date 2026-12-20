"""Create the public checkpoint archive and a SHA-256 manifest for release v3.0.0."""
import csv
import hashlib
import os
import time
import zipfile

ROOT = r"D:\Post_Doctor\Dr. Mostafa\Enhanced_Residual_Autoencoder\Dr. Omar\Review_07122026"
SOURCES = [
    ("base_published", os.path.join(ROOT, "R2_C1_ablation", "ckpts")),
    ("component_removal_single_runs", os.path.join(ROOT, "Final GPU Run", "R2_C1_ablation", "ckpts")),
    ("unified_budget_single_runs", os.path.join(ROOT, "Final GPU Run", "R2_C2_training_budget", "ckpts")),
]
OUT_DIR = os.path.join(ROOT, "R3_revision", "dist")
os.makedirs(OUT_DIR, exist_ok=True)
archive_path = os.path.join(OUT_DIR, "LARA_revision_v3.0.0_checkpoints.zip")
manifest_path = os.path.join(OUT_DIR, "LARA_revision_v3.0.0_checkpoint_manifest.csv")


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


rows = []
t0 = time.time()
with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_STORED, allowZip64=True) as zf:
    for group, folder in SOURCES:
        for name in sorted(os.listdir(folder)):
            if not name.endswith(".pth"):
                continue
            src = os.path.join(folder, name)
            arc = f"{group}/{name}"
            zf.write(src, arcname=arc)
            rows.append({
                "group": group,
                "checkpoint_file": name,
                "archive_path": arc,
                "size_bytes": os.path.getsize(src),
                "sha256": sha256(src),
                "source_relative_path": os.path.relpath(src, ROOT).replace("\\", "/"),
            })
            print(f"added {arc} ({os.path.getsize(src)/1e6:.1f} MB)", flush=True)

with open(manifest_path, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

print(f"wrote {archive_path} ({os.path.getsize(archive_path)/1e6:.1f} MB), "
      f"{len(rows)} checkpoints, {time.time()-t0:.1f} s", flush=True)
