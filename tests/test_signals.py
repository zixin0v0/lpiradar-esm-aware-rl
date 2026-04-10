# -*- coding: utf-8 -*-
from pathlib import Path

import numpy as np

from lpiradar.config import SignalType
from lpiradar.preprocess.pipeline import preprocess_pipeline
from lpiradar.signal.bpsk import BPSKSignal
from lpiradar.signal.costas import CostasSignal
from lpiradar.signal.lfm import LFMSignal
from lpiradar.signal.polyphase import FrankSignal, P1Signal, P2Signal, P3Signal, P4Signal
from lpiradar.signal.polytime import T1Signal, T2Signal, T3Signal, T4Signal
from lpiradar.signal.visual_check import visual_check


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


def test_waveform_generation_and_preprocess_shape():
    for _, gen_cls in GENERATORS.items():
        gen = gen_cls()
        gen.randomize_params()
        gen.validate_bandwidth()

        signal = gen.generate(snr_db=0.0)
        assert np.iscomplexobj(signal)
        assert len(signal) == gen.n_samples

        image = preprocess_pipeline(signal, output_size=224)
        assert image.shape == (224, 224)
        assert image.dtype == np.uint8


def test_visual_check_outputs(tmp_path: Path):
    out_dir = tmp_path / "signal_plots"
    saved_paths = visual_check(snr_db=0.0, output_dir=out_dir)
    assert len(saved_paths) == len(GENERATORS)
    for p in saved_paths:
        assert p.exists()
        assert p.suffix.lower() == ".png"
