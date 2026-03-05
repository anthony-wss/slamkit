"""
Inference script for Speech2SpeechLM models.

Loads a trained Speech2SpeechLM checkpoint, runs inference on a sample from
the bench dataset, and decodes generated WavTokenizer tokens to audio.
"""

import os
import sys
import json
import logging
from pathlib import Path
from omegaconf import DictConfig
import hydra
import torch
import torchaudio

logger = logging.getLogger(__name__)

os.environ['TOKENIZERS_PARALLELISM'] = 'false'


def load_sample(bench_path: str, sample_index: int) -> dict:
    """Load a single sample from the bench JSONL dataset."""
    with open(bench_path, 'r') as f:
        for i, line in enumerate(f):
            if i == sample_index:
                return json.loads(line)
    raise IndexError(f"Sample index {sample_index} out of range")


def extract_audio_segment(audio_path: str, start_time: float, end_time: float):
    """Extract an audio segment by time range. Returns (numpy_array, sample_rate)."""
    waveform, sr = torchaudio.load(audio_path)
    start_sample = int(start_time * sr)
    end_sample = int(end_time * sr)
    segment = waveform[:, start_sample:end_sample]
    if segment.shape[0] > 1:
        segment = segment.mean(dim=0, keepdim=True)
    return segment.squeeze(0).numpy(), sr


def build_input_sequence(model, sample: dict, audio_base_path: str, max_context_turns: int, device: str):
    """
    Build the input embedding sequence for inference.

    Follows the same format as Speech2SpeechDataCollator._process_single_sample(),
    but stops at the assistant prefix (no ground-truth response).
    """
    context = sample.get('context', [])
    user_input = sample['user_input']
    metadata = sample.get('metadata', {})
    podcast_id = metadata.get('podcast_id', '0001').zfill(4)
    audio_path = os.path.join(audio_base_path, f"MSP-PODCAST_{podcast_id}.flac")

    # Limit context turns
    if len(context) > max_context_turns:
        context = context[-max_context_turns:]

    # Collect audio segments for batch Whisper processing
    audio_segments = []
    audio_srs = []

    for turn in context:
        audio, sr = extract_audio_segment(audio_path, turn['start'], turn['end'])
        audio_segments.append(audio)
        audio_srs.append(sr)

    # User input audio
    user_audio, user_sr = extract_audio_segment(audio_path, user_input['start'], user_input['end'])
    audio_segments.append(user_audio)
    audio_srs.append(user_sr)

    # Extract Whisper embeddings for all audio segments in one batch
    all_audio_embeds = model.extract_whisper_embeddings(audio_segments, audio_srs)

    tokenizer = model.tokenizer
    embed_fn = model.get_input_embeddings()

    all_embeds = []

    # Process context turns
    for i, turn in enumerate(context):
        role = turn['role']
        text = turn['text']

        prefix = f"<|im_start|>{role}\nAudio: "
        prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)

        suffix = f"\n{text}<|im_end|>\n"
        suffix_ids = tokenizer.encode(suffix, add_special_tokens=False)

        with torch.no_grad():
            prefix_emb = embed_fn(torch.tensor(prefix_ids, device=device))
            suffix_emb = embed_fn(torch.tensor(suffix_ids, device=device))

        audio_emb = all_audio_embeds[i]
        turn_emb = torch.cat([prefix_emb, audio_emb, suffix_emb], dim=0)
        all_embeds.append(turn_emb)

    # Process user input
    user_prefix = "<|im_start|>user\nAudio: "
    user_prefix_ids = tokenizer.encode(user_prefix, add_special_tokens=False)

    user_suffix = f"\n{user_input['text']}<|im_end|>\n"
    user_suffix_ids = tokenizer.encode(user_suffix, add_special_tokens=False)

    with torch.no_grad():
        user_prefix_emb = embed_fn(torch.tensor(user_prefix_ids, device=device))
        user_suffix_emb = embed_fn(torch.tensor(user_suffix_ids, device=device))

    user_audio_emb = all_audio_embeds[-1]
    user_emb = torch.cat([user_prefix_emb, user_audio_emb, user_suffix_emb], dim=0)
    all_embeds.append(user_emb)

    # Assistant prefix (generation starts here)
    assistant_prefix = "<|im_start|>assistant\n"
    assistant_prefix_ids = tokenizer.encode(assistant_prefix, add_special_tokens=False)

    with torch.no_grad():
        assistant_prefix_emb = embed_fn(torch.tensor(assistant_prefix_ids, device=device))

    all_embeds.append(assistant_prefix_emb)

    # Concatenate and add batch dimension, cast to model dtype
    inputs_embeds = torch.cat(all_embeds, dim=0).unsqueeze(0)
    inputs_embeds = inputs_embeds.to(dtype=model.language_model.dtype)
    attention_mask = torch.ones(inputs_embeds.shape[:2], dtype=torch.long, device=device)

    return inputs_embeds, attention_mask


def decode_generated_tokens(model, generated_ids: list):
    """
    Parse generated token IDs into text response and WavTokenizer codes.

    Returns:
        text_response: str - the decoded text portion
        wav_codes: torch.Tensor or None - WavTokenizer discrete codes (0-4095)
    """
    tokenizer = model.tokenizer
    wav_offset = model.wav_token_offset
    wav_end = wav_offset + model.wavtokenizer_vocab_size

    wav_code_list = []
    text_token_ids = []

    for tid in generated_ids:
        if wav_offset <= tid < wav_end:
            wav_code_list.append(tid - wav_offset)
        else:
            text_token_ids.append(tid)

    text_response = tokenizer.decode(text_token_ids, skip_special_tokens=True).strip()
    wav_codes = torch.tensor(wav_code_list, dtype=torch.long) if wav_code_list else None

    return text_response, wav_codes


def decode_wavtokenizer_to_audio(wav_codes: torch.Tensor, wavtokenizer, device: str):
    """
    Decode WavTokenizer discrete codes to audio waveform.

    Args:
        wav_codes: 1D tensor of discrete codes (0-4095)
        wavtokenizer: WavTokenizer model instance
        device: device string

    Returns:
        audio_out: tensor of shape [1, num_samples] at 24kHz
    """
    # codes_to_features expects shape [n_q, 1, T] or [n_q, T]
    codes_tensor = wav_codes.unsqueeze(0).to(device)  # [1, T] for single codebook
    features = wavtokenizer.codes_to_features(codes_tensor)
    bandwidth_id = torch.tensor([0]).to(device)
    audio_out = wavtokenizer.decode(features, bandwidth_id=bandwidth_id)
    return audio_out


@hydra.main(config_name='infer_speech2speech', config_path='../config', version_base="1.3")
def main(cfg: DictConfig):
    """Run inference on a single sample from the bench dataset."""

    if cfg.model.checkpoint_path is None or cfg.model.checkpoint_path == '???':
        raise ValueError("model.checkpoint_path must be specified")

    # Add WavTokenizer to path for imports
    wavtokenizer_dir = Path(cfg.wavtokenizer.config_path).parent.parent
    sys.path.insert(0, str(wavtokenizer_dir))

    from slamkit.model.speech2speech_lm import Speech2SpeechLM
    from decoder.pretrained import WavTokenizer

    device = cfg.device if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")

    # Load Speech2SpeechLM
    logger.info(f"Loading Speech2SpeechLM from {cfg.model.checkpoint_path}...")
    model = Speech2SpeechLM.from_pretrained(str(cfg.model.checkpoint_path), device=device)
    model.eval()
    logger.info("Speech2SpeechLM loaded successfully")

    # Load WavTokenizer decoder
    logger.info(f"Loading WavTokenizer from {cfg.wavtokenizer.model_path}...")
    wavtokenizer = WavTokenizer.from_pretrained0802(
        cfg.wavtokenizer.config_path,
        cfg.wavtokenizer.model_path,
    )
    wavtokenizer = wavtokenizer.to(device)
    wavtokenizer.eval()
    logger.info("WavTokenizer loaded successfully")

    # Load sample
    logger.info(f"Loading sample {cfg.data.sample_index} from {cfg.data.bench_path}...")
    sample = load_sample(cfg.data.bench_path, cfg.data.sample_index)
    logger.info(f"Sample loaded: podcast_id={sample['metadata']['podcast_id']}")

    # Build input sequence
    logger.info("Building input sequence...")
    inputs_embeds, attention_mask = build_input_sequence(
        model, sample, cfg.data.audio_base_path,
        cfg.data.max_context_turns, device
    )
    logger.info(f"Input sequence length: {inputs_embeds.shape[1]}")

    # Generate
    logger.info(f"Generating (max_new_tokens={cfg.inference.max_new_tokens})...")
    with torch.no_grad():
        output_ids = model.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            max_new_tokens=cfg.inference.max_new_tokens,
            do_sample=cfg.inference.do_sample,
            temperature=cfg.inference.temperature if cfg.inference.do_sample else 1.0,
            top_p=cfg.inference.top_p if cfg.inference.do_sample else 1.0,
            pad_token_id=model.tokenizer.pad_token_id or model.tokenizer.eos_token_id,
            eos_token_id=model.tokenizer.eos_token_id,
        )

    generated_ids = output_ids[0].cpu().tolist()
    logger.info(f"Generated {len(generated_ids)} tokens")

    # Parse output
    text_response, wav_codes = decode_generated_tokens(model, generated_ids)

    # Display results
    print("\n" + "=" * 60)
    print("Ground Truth:")
    print(f"  {sample['model_response']['text']}")
    print()
    print("Generated Text:")
    print(f"  {text_response}")
    print()
    print(f"Generated tokens: {len(generated_ids)}")
    print(f"WavTokenizer codes: {len(wav_codes) if wav_codes is not None else 0}")

    # Full generated sequence (with special tokens) for debugging
    full_decoded = model.tokenizer.decode(generated_ids, skip_special_tokens=False)
    print(f"\nFull generated sequence:")
    print(f"  {full_decoded[:500]}{'...' if len(full_decoded) > 500 else ''}")
    print("=" * 60)

    # Save outputs
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"sample_{cfg.data.sample_index}"

    # Save context and user input audio for debugging
    sample_data = sample
    metadata = sample_data.get('metadata', {})
    podcast_id = metadata.get('podcast_id', '0001').zfill(4)
    audio_file = os.path.join(cfg.data.audio_base_path, f"MSP-PODCAST_{podcast_id}.flac")

    context = sample_data.get('context', [])
    for i, turn in enumerate(context):
        seg_audio, seg_sr = extract_audio_segment(audio_file, turn['start'], turn['end'])
        seg_path = output_dir / f"{prefix}_context_{i}_{turn['role']}.wav"
        torchaudio.save(str(seg_path), torch.tensor(seg_audio).unsqueeze(0), seg_sr)
        print(f"Context {i} ({turn['role']}) saved to: {seg_path}")

    user_input = sample_data['user_input']
    user_seg, user_seg_sr = extract_audio_segment(audio_file, user_input['start'], user_input['end'])
    user_seg_path = output_dir / f"{prefix}_user_input.wav"
    torchaudio.save(str(user_seg_path), torch.tensor(user_seg).unsqueeze(0), user_seg_sr)
    print(f"User input saved to: {user_seg_path}")

    # Save ground truth response audio
    model_resp = sample_data['model_response']
    gt_audio, gt_sr = extract_audio_segment(audio_file, model_resp['start'], model_resp['end'])
    gt_path = output_dir / f"{prefix}_ground_truth.wav"
    torchaudio.save(str(gt_path), torch.tensor(gt_audio).unsqueeze(0), gt_sr)
    print(f"Ground truth audio saved to: {gt_path}")

    # Save generated text
    text_path = output_dir / f"{prefix}.txt"
    with open(text_path, 'w') as f:
        f.write(f"Ground Truth: {sample['model_response']['text']}\n")
        f.write(f"Generated: {text_response}\n")
    print(f"\nText saved to: {text_path}")

    # Save codecs and decode to audio
    if wav_codes is not None and len(wav_codes) > 0:
        # Save raw codec codes as .pt
        codes_path = output_dir / f"{prefix}_codes.pt"
        torch.save(wav_codes, str(codes_path))
        print(f"Codes saved to: {codes_path} ({len(wav_codes)} codes)")

        # Decode to audio
        logger.info(f"Decoding {len(wav_codes)} WavTokenizer codes to audio...")
        audio_out = decode_wavtokenizer_to_audio(wav_codes, wavtokenizer, device)

        audio_path = output_dir / f"{prefix}.wav"
        torchaudio.save(
            str(audio_path),
            audio_out.cpu(),
            sample_rate=24000,
            encoding='PCM_S',
            bits_per_sample=16,
        )
        print(f"Audio saved to: {audio_path}")
        print(f"Duration: {audio_out.shape[-1] / 24000:.2f}s")
    else:
        print("\nNo WavTokenizer tokens generated - no audio to save.")


if __name__ == "__main__":
    main()
