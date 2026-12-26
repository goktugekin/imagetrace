"""Tek karar yolunu gerçek JPEG dosyalarında kontrol et."""
from pathlib import Path
import csv, hashlib, json, sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import app


def run(source, output):
    rf, err = app.get_active_model_bundle(app.resolve_model_path())
    ai = app.get_active_ai_bundle(app.resolve_ai_model_path())
    region = app.get_active_region_bundle(app.resolve_region_model_path())
    if source.is_dir():
        paths = sorted(source.glob("*.jpg"))
    else:
        with source.open(encoding="utf-8-sig") as stream:
            paths = [ROOT / row["file"] for row in csv.DictReader(stream)]
    if not paths:
        raise ValueError("JPEG bulunamadı.")
    rows = []
    for path in paths:
        data = path.read_bytes()
        result = app.analyze_combined(data, rf, ai_bundle=ai, region_bundle=region)
        title, note = result["joint_decision"]
        report = result["user_report"]
        if result["complete"] and (title, note) != (report.verdict_title, report.verdict_summary):
            raise AssertionError(path)
        rows.append(dict(file=path.name, sha=hashlib.sha256(data).hexdigest(), title=title,
                         note=note, complete=result["complete"]))
        print(path.name, title, flush=True)
    output.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf8")
    if not all(row["complete"] for row in rows):
        raise RuntimeError("Eksik analizler var. Başarı oranı hesaplanmadı.")


if __name__ == "__main__":
    run(ROOT / "deney/list.csv", ROOT / "deney/asama1_liste.json")

