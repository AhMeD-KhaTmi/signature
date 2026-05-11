import re
import shutil
from pathlib import Path


def infer_label(name: str):
    lower = name.lower()
    if lower.startswith("original"):
        return "genuine"
    if lower.startswith("forgeries") or lower.startswith("forgery"):
        return "forged"

    marker = re.search(r"-(g|f)-", lower)
    if marker:
        return "genuine" if marker.group(1) == "g" else "forged"

    return None


def find_writer_dirs(root: Path):
    return sorted([p for p in root.rglob("*") if p.is_dir() and p.name.isdigit()], key=lambda p: (len(p.parts), p.as_posix()))


def main():
    project_root = Path(__file__).resolve().parent
    raw_root = project_root / "data" / "raw"
    out_root = project_root / "data" / "signatures_combined"

    if not raw_root.exists():
        raise FileNotFoundError(f"Raw dataset folder not found: {raw_root}")

    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    writer_id = 1
    total_genuine = 0
    total_forged = 0

    for writer_dir in find_writer_dirs(raw_root):
        images = [p for p in writer_dir.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}]
        if not images:
            continue

        dest_writer = out_root / str(writer_id)
        dest_writer.mkdir(parents=True, exist_ok=True)

        g_idx = 1
        f_idx = 1

        for image_path in sorted(images):
            label = infer_label(image_path.name)
            if label is None:
                continue

            if label == "genuine":
                new_name = f"original_{writer_id}_{g_idx}{image_path.suffix.lower()}"
                g_idx += 1
                total_genuine += 1
            else:
                new_name = f"forgeries_{writer_id}_{f_idx}{image_path.suffix.lower()}"
                f_idx += 1
                total_forged += 1

            shutil.copy2(image_path, dest_writer / new_name)

        if g_idx == 1 and f_idx == 1:
            shutil.rmtree(dest_writer, ignore_errors=True)
            continue

        writer_id += 1

    print(f"[done] writers: {writer_id - 1}")
    print(f"[done] genuine: {total_genuine}")
    print(f"[done] forged:  {total_forged}")
    print(f"[done] output:  {out_root}")


if __name__ == "__main__":
    main()
