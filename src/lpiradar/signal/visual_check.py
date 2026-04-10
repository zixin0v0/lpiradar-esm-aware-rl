from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from lpiradar.config import FS, SignalType
from lpiradar.preprocess.cwd import choi_williams_distribution
from lpiradar.preprocess.pipeline import preprocess_pipeline
from lpiradar.signal.bpsk import BPSKSignal
from lpiradar.signal.costas import CostasSignal
from lpiradar.signal.lfm import LFMSignal
from lpiradar.signal.polyphase import FrankSignal, P1Signal, P2Signal, P3Signal, P4Signal
from lpiradar.signal.polytime import T1Signal, T2Signal, T3Signal, T4Signal

matplotlib.use("Agg")


GENERATORS = {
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


def visual_check(snr_db: float = 0.0, output_dir: Path | str = ".") -> list[Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    for sig_type, gen_cls in GENERATORS.items():
        gen = gen_cls()
        gen.randomize_params()
        gen.validate_bandwidth()

        clean = gen._generate_clean(gen.n_samples)
        assert len(clean) == gen.n_samples
        assert np.sum(np.abs(clean) ** 2) > 0.0

        noisy = gen.generate(snr_db)
        cwd_tf = choi_williams_distribution(noisy, n_freq_bins=128)
        binary = preprocess_pipeline(noisy)
        assert binary.shape == (224, 224)

        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        fig.suptitle(f"{sig_type.name} (SNR={snr_db}dB)", fontsize=14, fontweight="bold")

        n_show = min(500, len(noisy))
        t_us = np.arange(n_show) / FS * 1e6
        axes[0].plot(t_us, np.real(noisy[:n_show]), linewidth=0.5)
        axes[0].set_title("Time Domain (Real)")
        axes[0].set_xlabel("Time (us)")
        axes[0].set_ylabel("Amplitude")

        axes[1].imshow(
            10 * np.log10(cwd_tf + 1e-10),
            aspect="auto",
            origin="lower",
            cmap="jet",
        )
        axes[1].set_title("CWD Time-Frequency")
        axes[1].set_xlabel("Time")
        axes[1].set_ylabel("Frequency")

        axes[2].imshow(binary, cmap="gray", aspect="equal")
        axes[2].set_title("Binarized (224x224)")
        axes[2].axis("off")

        plt.tight_layout()
        save_path = output_dir / f"{sig_type.name}.png"
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(save_path)

    return saved_paths
