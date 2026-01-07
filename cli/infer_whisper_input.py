"""
Inference script for WhisperInputLM models.

Generates text responses from audio + optional text inputs using trained models.
"""

import os
import logging
from pathlib import Path
from omegaconf import DictConfig
import hydra
import torch

logger = logging.getLogger(__name__)

# Disable fast tokenizers parallelism
os.environ['TOKENIZERS_PARALLELISM'] = 'false'


@hydra.main(config_name='infer_whisper_input', config_path='../config', version_base="1.3")
def main(cfg: DictConfig):
    """Run inference on a single audio file."""

    # Validate required parameters
    if cfg.model.checkpoint_path is None or cfg.model.checkpoint_path == '???':
        raise ValueError("model.checkpoint_path must be specified")
    if cfg.audio_path is None or cfg.audio_path == '???':
        raise ValueError("audio_path must be specified")

    # Import dependencies
    from slamkit.model import WhisperInputLM
    from transformers import AutoTokenizer
    import torchaudio

    # Check audio file exists
    audio_path = Path(cfg.audio_path)
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    logger.info(f"Loading model from {cfg.model.checkpoint_path}...")
    device = cfg.device if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")

    # Load model
    try:
        model = WhisperInputLM.from_pretrained(
            str(cfg.model.checkpoint_path),
            device=device,
        )
        model.eval()
        logger.info("Model loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise

    # Load tokenizer
    logger.info(f"Loading tokenizer: {cfg.model.language_model_name}")
    tokenizer = AutoTokenizer.from_pretrained(
        cfg.model.language_model_name,
        trust_remote_code=True
    )

    # Add special tokens (matching training)
    special_tokens = ["<|im_start|>", "<|im_end|>"]
    if special_tokens[0] not in tokenizer.get_vocab():
        tokenizer.add_special_tokens({"additional_special_tokens": special_tokens})

    # Load and validate audio
    logger.info(f"Loading audio from: {audio_path}")
    try:
        waveform, sample_rate = torchaudio.load(str(audio_path))

        # Convert stereo to mono if needed
        if waveform.shape[0] > 1:
            logger.info("Converting stereo audio to mono")
            waveform = waveform.mean(dim=0, keepdim=True)

        audio_array = waveform.squeeze(0).numpy()
        logger.info(f"Audio loaded: {len(audio_array) / sample_rate:.2f} seconds at {sample_rate} Hz")
    except Exception as e:
        logger.error(f"Failed to load audio: {e}")
        raise

    # Extract Whisper embeddings
    logger.info("Extracting Whisper embeddings...")
    with torch.no_grad():
        audio_embeddings = model.extract_whisper_embeddings(
            [audio_array],
            [sample_rate]
        )
    # audio_embeddings: [1, num_frames, lm_hidden_size]
    audio_emb = audio_embeddings[0]  # [num_frames, lm_hidden_size]
    logger.info(f"Audio embeddings extracted: {audio_emb.shape[0]} frames")

    # Construct prompt sequence with audio
    user_prefix = "<|im_start|>user\nAudio: "

    if cfg.include_transcription and cfg.text_input:
        # With transcription: <|im_start|>user\nAudio: <embeddings>\nTranscription: {text}<|im_end|>
        user_suffix = f"\nTranscription: {cfg.text_input}<|im_end|>\n"
        logger.info(f"Including transcription: {cfg.text_input}")
    else:
        # Without transcription: <|im_start|>user\nAudio: <embeddings><|im_end|>
        user_suffix = "<|im_end|>\n"
        logger.info("Audio-only mode (no transcription)")

    assistant_prefix = "<|im_start|>assistant\n"

    # Tokenize text parts
    user_prefix_ids = tokenizer.encode(user_prefix, add_special_tokens=False)
    user_suffix_ids = tokenizer.encode(user_suffix, add_special_tokens=False)
    assistant_prefix_ids = tokenizer.encode(assistant_prefix, add_special_tokens=False)

    # Get embeddings for text tokens
    with torch.no_grad():
        user_prefix_emb = model.language_model.get_input_embeddings()(
            torch.tensor(user_prefix_ids, device=device)
        )
        user_suffix_emb = model.language_model.get_input_embeddings()(
            torch.tensor(user_suffix_ids, device=device)
        )
        assistant_prefix_emb = model.language_model.get_input_embeddings()(
            torch.tensor(assistant_prefix_ids, device=device)
        )

    # Concatenate embeddings: user_prefix + audio + user_suffix + assistant_prefix
    inputs_embeds = torch.cat([
        user_prefix_emb,
        audio_emb,
        user_suffix_emb,
        assistant_prefix_emb
    ], dim=0).unsqueeze(0)  # Add batch dimension: [1, seq_len, hidden_size]

    # Create attention mask (all 1s)
    attention_mask = torch.ones(inputs_embeds.shape[:2], dtype=torch.long, device=device)

    logger.info(f"Generating response (max {cfg.inference.max_new_tokens} tokens)...")
    logger.info(f"Input sequence length: {inputs_embeds.shape[1]} (audio frames: {audio_emb.shape[0]})")

    # Generate
    with torch.no_grad():
        output_ids = model.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            max_new_tokens=cfg.inference.max_new_tokens,
            do_sample=cfg.inference.do_sample,
            temperature=cfg.inference.temperature if cfg.inference.do_sample else 1.0,
            top_p=cfg.inference.top_p if cfg.inference.do_sample else 1.0,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    # Decode generated tokens
    # When using inputs_embeds, generate() returns only the newly generated tokens (not input + generated)
    # So we can directly use the output without skipping the input portion
    generated_ids = output_ids[0].cpu().tolist()

    # Decode text
    text_response = tokenizer.decode(generated_ids, skip_special_tokens=False)

    # Clean up text (remove special tokens for display)
    text_display = text_response.replace("<|im_end|>", "").strip()

    # Print to stdout
    print("\n" + "=" * 60)
    print("Generated Response:")
    print("=" * 60)
    print(text_display)
    print("=" * 60)
    print(f"\nGenerated {len(generated_ids)} tokens")

    # Optionally save to file
    if cfg.inference.output_path:
        output_path = Path(cfg.inference.output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w') as f:
            f.write(text_display)

        logger.info(f"Response saved to: {output_path}")


if __name__ == "__main__":
    main()
