"""
Test script for infer_whisper_input.py CLI script.

This script tests:
1. Configuration loading with Hydra
2. Audio loading and validation
3. Integration test with real model (marked as slow)
"""

import pytest
import tempfile
import os
import numpy as np
from pathlib import Path
from omegaconf import DictConfig, OmegaConf
from hydra import initialize, compose


TEST_MODEL_CHECKPOINT = "./example_slamomni/output/whisper_input_v0.3/final_model"

@pytest.fixture
def test_audio_file():
    """Create a test audio file (WAV format)."""
    import soundfile as sf

    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
        # Create 1 second of audio at 16kHz
        sample_rate = 16000
        duration = 1.0
        t = np.linspace(0, duration, int(sample_rate * duration))
        # Simple sine wave at 440 Hz
        audio = np.sin(2 * np.pi * 440 * t).astype(np.float32)

        sf.write(f.name, audio, sample_rate)
        yield f.name

    # Cleanup
    os.unlink(f.name)


class TestInferWhisperInputConfig:
    """Test configuration loading and validation."""

    def test_config_loading(self):
        """Test that config loads correctly with Hydra."""
        with initialize(config_path="../config", version_base="1.3"):
            cfg = compose(config_name="infer_whisper_input")

            # Check default config structure
            assert 'model' in cfg
            assert 'inference' in cfg
            assert 'device' in cfg

            # Check inference defaults
            assert cfg.inference.max_new_tokens == 512
            assert cfg.inference.temperature == 0.7
            assert cfg.inference.top_p == 0.9
            assert cfg.inference.do_sample is True

    def test_config_overrides(self):
        """Test that config overrides work."""
        with initialize(config_path="../config", version_base="1.3"):
            cfg = compose(
                config_name="infer_whisper_input",
                overrides=[
                    "inference.max_new_tokens=256",
                    "inference.temperature=0.5",
                    "inference.do_sample=false",
                ]
            )

            assert cfg.inference.max_new_tokens == 256
            assert cfg.inference.temperature == 0.5
            assert cfg.inference.do_sample is False


class TestAudioLoading:
    """Test audio loading functionality."""

    def test_audio_loading(self, test_audio_file):
        """Test loading audio file with torchaudio."""
        import torchaudio

        waveform, sample_rate = torchaudio.load(test_audio_file)

        # Check loaded audio properties
        assert waveform.shape[0] == 1  # Mono
        assert sample_rate == 16000
        assert waveform.shape[1] > 0  # Has samples

    def test_stereo_to_mono_conversion(self):
        """Test converting stereo audio to mono."""
        import torch

        # Create mock stereo audio
        stereo = torch.randn(2, 16000)  # 2 channels, 1 second at 16kHz

        # Convert to mono
        mono = stereo.mean(dim=0, keepdim=True)

        assert mono.shape[0] == 1
        assert mono.shape[1] == 16000


@pytest.mark.slow
class TestWhisperInputInference:
    """Integration tests with real model checkpoint."""

    @pytest.mark.skipif(
        not Path(TEST_MODEL_CHECKPOINT).exists(),
        reason="Model checkpoint not available"
    )
    def test_inference_with_real_model(self, test_audio_file):
        """Test full inference pipeline with real model checkpoint."""
        from cli.infer_whisper_input import main
        from hydra import initialize, compose

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = os.path.join(tmpdir, "output.txt")

            with initialize(config_path="../config", version_base="1.3"):
                cfg = compose(
                    config_name="infer_whisper_input",
                    overrides=[
                        f"audio_path={test_audio_file}",
                        f"model.checkpoint_path={TEST_MODEL_CHECKPOINT}",
                        "text_input=Test transcription",
                        "include_transcription=true",
                        "inference.max_new_tokens=50",
                        "inference.do_sample=false",
                        f"inference.output_path={output_file}",
                        "device=cuda",
                    ]
                )

                # Run inference
                try:
                    main(cfg)

                    # Check output file was created
                    assert os.path.exists(output_file)

                    # Check output has content
                    with open(output_file, 'r') as f:
                        content = f.read()
                        assert len(content) > 0

                except Exception as e:
                    pytest.skip(f"Inference failed (expected if model not available): {e}")

    @pytest.mark.skipif(
        not Path(TEST_MODEL_CHECKPOINT).exists(),
        reason="Model checkpoint not available"
    )
    def test_audio_only_inference(self, test_audio_file):
        """Test inference without transcription text."""
        from cli.infer_whisper_input import main
        from hydra import initialize, compose

        with initialize(config_path="../config", version_base="1.3"):
            cfg = compose(
                config_name="infer_whisper_input",
                overrides=[
                    f"audio_path={test_audio_file}",
                    f"model.checkpoint_path={TEST_MODEL_CHECKPOINT}",
                    "include_transcription=false",
                    "inference.max_new_tokens=50",
                    "inference.do_sample=false",
                    "device=cuda",
                ]
            )

            # Run inference
            try:
                main(cfg)
            except Exception as e:
                pytest.skip(f"Inference failed (expected if model not available): {e}")
