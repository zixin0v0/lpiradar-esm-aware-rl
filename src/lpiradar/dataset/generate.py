# -*- coding: utf-8 -*-
"""LPI waveform dataset generation."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
from tqdm import tqdm

from lpiradar.config import SIGNAL_LABELS, TF_IMAGE_SIZE, SignalType
from lpiradar.preprocess.pipeline import preprocess_pipeline
from lpiradar.signal.bpsk import BPSKSignal
from lpiradar.signal.costas import CostasSignal
from lpiradar.signal.lfm import LFMSignal
from lpiradar.signal.polyphase import FrankSignal, P1Signal, P2Signal, P3Signal, P4Signal
from lpiradar.signal.polytime import T1Signal, T2Signal, T3Signal, T4Signal


SIGNAL_GENERATORS = {
    SignalType.LFM: LFMSignal,
    SignalType.COSTAS: CostasSignal,
    SignalType.BPSK: BPSKSignal,
    SignalType.FRANK: FrankSignal,
    SignalType.P1: P1Signal,
    SignalType.P2: P2Signal,
    SignalType.P3: P3Signal,
    SignalType.P4: P4Signal,
    SignalType.T1: T1Signal,
    SignalType.T2: T2Signal,
    SignalType.T3: T3Signal,
    SignalType.T4: T4Signal,
}


def generate_single_sample(signal_type: SignalType, snr_db: float, output_size: int = TF_IMAGE_SIZE):
    gen_cls = SIGNAL_GENERATORS[signal_type]
    gen = gen_cls()
    gen.randomize_params()
    signal = gen.generate(snr_db)
    image = preprocess_pipeline(signal, output_size=output_size)
    return image, gen


def generate_dataset(
    num_per_class: int,
    snr_min: float,
    snr_max: float,
    output_path: Path,
    output_size: int = TF_IMAGE_SIZE,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    total_samples = num_per_class * len(SignalType)
    all_images = np.zeros((total_samples, output_size, output_size), dtype=np.uint8)
    all_labels = np.zeros(total_samples, dtype=np.int32)
    all_snrs = np.zeros(total_samples, dtype=np.float32)
    all_params = np.zeros((total_samples, 3), dtype=np.float32)  # [fc, B_or_Ncc, snr]

    idx = 0
    pbar = tqdm(total=total_samples, desc="Generating dataset")

    for sig_type in SignalType:
        label = SIGNAL_LABELS[sig_type]
        count = 0
        while count < num_per_class:
            snr_db = np.random.uniform(snr_min, snr_max)
            try:
                image, gen = generate_single_sample(sig_type, snr_db, output_size)
                all_images[idx] = image
                all_labels[idx] = label
                all_snrs[idx] = snr_db

                freq = getattr(gen, "fc", getattr(gen, "f0", getattr(gen, "base_freq", 0.0)))
                p2 = getattr(gen, "B", getattr(gen, "Ncc", getattr(gen, "n_hops", 0.0)))
                all_params[idx] = [freq, p2, snr_db]

                idx += 1
                count += 1
                pbar.update(1)
            except Exception:
                # Retry with a fresh random sample.
                continue

    pbar.close()

    with h5py.File(output_path, "w") as f:
        f.create_dataset("images", data=all_images, compression="gzip", compression_opts=4)
        f.create_dataset("labels", data=all_labels)
        f.create_dataset("snrs", data=all_snrs)
        f.create_dataset("params", data=all_params)
        f.attrs["num_classes"] = len(SignalType)
        f.attrs["image_size"] = output_size
        f.attrs["snr_range"] = [snr_min, snr_max]
        f.attrs["num_per_class"] = num_per_class
        for st in SignalType:
            f.attrs[f"class_{SIGNAL_LABELS[st]}"] = st.name

    return output_path
