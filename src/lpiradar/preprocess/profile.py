import json
import time
from pathlib import Path

import numpy as np

from lpiradar.preprocess.pipeline import preprocess_pipeline
from lpiradar.signal.lfm import LFMSignal


def profile_preprocess(metrics_path: Path | None = None) -> dict:
    gen = LFMSignal()
    gen.randomize_params()
    signal = gen.generate(snr_db=0)

    start_time = time.time()
    image = preprocess_pipeline(signal, output_size=224)
    elapsed = time.time() - start_time

    result = {
        "signal_length": int(len(signal)),
        "preprocess_seconds": float(elapsed),
        "image_shape": [int(image.shape[0]), int(image.shape[1])],
        "image_unique_values": [int(v) for v in np.unique(image)],
    }

    if metrics_path is not None:
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    return result
