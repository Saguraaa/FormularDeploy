"""Run both local OCR models on the prepared examples and record the results."""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_ROOT / "outputs" / "smoke_results.json"


def main() -> None:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from formula_deployment.config import EXAMPLES_DIR
    from formula_deployment.images import load_image
    from formula_deployment.pipeline import MODEL_IDS, FormulaPipeline

    pipeline = FormulaPipeline()
    results = []
    for filename in ("10.jpg", "103.jpg"):
        path = EXAMPLES_DIR / filename
        result = pipeline.predict(load_image(path.read_bytes()), MODEL_IDS)
        result["example"] = filename
        results.append(result)
        timing = result["timings"]
        print(
            f"{filename}: {result['detector']['count']} boxes, "
            f"load {timing['load_ms']:.1f} ms, warmup {timing['warmup_ms']:.1f} ms, "
            f"detection {timing['detection_ms']:.1f} ms, processing {timing['processing_ms']:.1f} ms",
            flush=True,
        )
        for model in result["models"]:
            counts = dict.fromkeys(("correct", "incorrect", "uncertain"), 0)
            for formula in model["formulas"]:
                counts[formula["status"]] += 1
            ocr_ms = timing["ocr_ms"][model["id"]]
            print(f"  {model['label']}: {counts}, OCR {ocr_ms:.1f} ms", flush=True)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(results, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Results: {OUTPUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
