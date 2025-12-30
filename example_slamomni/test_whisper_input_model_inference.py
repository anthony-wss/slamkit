#!/usr/bin/env python3
"""
Test script for WhisperInputLM inference.
Generates text response from audio + text input.
"""

import torch
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(__file__).parent.parent))  # Add parent dir to path
from transformers import AutoTokenizer
from slamkit.model import WhisperInputLM


class WhisperInputInference:
    def __init__(
        self,
        model_path: str = "output/whisper_input/final_model",
        tokenizer_name: str = "Qwen/Qwen3-0.6B",
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        """
        Initialize the inference engine.

        Args:
            model_path: Path to the trained model checkpoint
            tokenizer_name: HuggingFace tokenizer name (should match the base LM)
            device: Device to run inference on
        """
        print(f"Loading model from {model_path}...")
        self.device = device

        # Load model
        model_path = Path(model_path).resolve()  # Convert to absolute path
        print(f"Loading WhisperInputLM model...")
        self.model = WhisperInputLM.from_pretrained(
            str(model_path),
            device=device,
        )
        self.model.eval()
        print(f"Model loaded on {device}")

        # Load tokenizer
        print(f"Loading tokenizer: {tokenizer_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_name,
            trust_remote_code=True
        )

        # Add special tokens (matching training)
        special_tokens = ["<|im_start|>", "<|im_end|>"]
        if special_tokens[0] not in self.tokenizer.get_vocab():
            self.tokenizer.add_special_tokens({"additional_special_tokens": special_tokens})

        print("Inference engine ready!\n")

    def generate_response(
        self,
        audio_path: str,
        user_text: str = "",
        include_transcription: bool = True,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        do_sample: bool = True,
    ):
        """
        Generate text response from audio + text input.

        Args:
            audio_path: Path to user audio file
            user_text: User's text input (transcription)
            include_transcription: Whether to include transcription in the prompt
            max_new_tokens: Maximum number of tokens to generate
            temperature: Sampling temperature (higher = more random)
            top_p: Nucleus sampling parameter
            do_sample: Whether to use sampling (False = greedy decoding)

        Returns:
            dict with 'text' (assistant response) and statistics
        """
        import torchaudio

        # Load audio
        print(f"Loading audio from: {audio_path}")
        waveform, sample_rate = torchaudio.load(audio_path)

        # Convert stereo to mono if needed
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        audio_array = waveform.squeeze(0).numpy()

        # Extract Whisper embeddings
        print("Extracting Whisper embeddings...")
        with torch.no_grad():
            audio_embeddings = self.model.extract_whisper_embeddings(
                [audio_array],
                [sample_rate]
            )
        # audio_embeddings: [1, num_frames, lm_hidden_size]
        audio_emb = audio_embeddings[0]  # [num_frames, lm_hidden_size]

        # Construct prompt sequence with audio
        user_prefix = "<|im_start|>user\nAudio: "

        if include_transcription:
            # With transcription: <|im_start|>user\nAudio: <embeddings>\nTranscription: {user_text}<|im_end|>
            user_suffix = f"\nTranscription: {user_text}<|im_end|>\n"
        else:
            # Without transcription: <|im_start|>user\nAudio: <embeddings><|im_end|>
            user_suffix = "<|im_end|>\n"

        assistant_prefix = "<|im_start|>assistant\n"

        # Tokenize text parts
        user_prefix_ids = self.tokenizer.encode(user_prefix, add_special_tokens=False)
        user_suffix_ids = self.tokenizer.encode(user_suffix, add_special_tokens=False)
        assistant_prefix_ids = self.tokenizer.encode(assistant_prefix, add_special_tokens=False)

        # Get embeddings for text tokens
        with torch.no_grad():
            user_prefix_emb = self.model.language_model.get_input_embeddings()(
                torch.tensor(user_prefix_ids, device=self.device)
            )
            user_suffix_emb = self.model.language_model.get_input_embeddings()(
                torch.tensor(user_suffix_ids, device=self.device)
            )
            assistant_prefix_emb = self.model.language_model.get_input_embeddings()(
                torch.tensor(assistant_prefix_ids, device=self.device)
            )

        # Concatenate embeddings: user_prefix + audio + user_suffix + assistant_prefix
        inputs_embeds = torch.cat([
            user_prefix_emb,
            audio_emb,
            user_suffix_emb,
            assistant_prefix_emb
        ], dim=0).unsqueeze(0)  # Add batch dimension: [1, seq_len, hidden_size]

        # Create attention mask (all 1s)
        attention_mask = torch.ones(inputs_embeds.shape[:2], dtype=torch.long, device=self.device)

        print(f"Generating response (max {max_new_tokens} tokens)...")
        print(f"Input sequence length: {inputs_embeds.shape[1]} (audio frames: {audio_emb.shape[0]})")

        # Generate
        with torch.no_grad():
            output_ids = self.model.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                temperature=temperature if do_sample else 1.0,
                top_p=top_p if do_sample else 1.0,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        # Decode generated tokens
        # output_ids shape: [1, total_length] (includes input + generated)
        # We need to skip the input portion
        input_length = inputs_embeds.shape[1]
        generated_ids = output_ids[0][input_length:].cpu().tolist()

        # Decode text
        text_response = self.tokenizer.decode(generated_ids, skip_special_tokens=False)

        # Clean up text (remove special tokens for display)
        text_display = text_response.replace("<|im_end|>", "").strip()

        return {
            "text": text_display,
            "num_tokens": len(generated_ids),
        }


def test_inference():
    print("=" * 60)
    print("  WhisperInputLM Inference Test")
    print("=" * 60)
    print()

    # Initialize inference engine
    inference = WhisperInputInference(
        model_path="output/whisper_input/final_model",
    )

    # Test with audio file + text
    audio_path = "/workspace/example_slamomni/sample.wav"  # TODO: Replace with actual audio file
    user_text = "What makes you different from other assistant models?"

    print(f"Audio: {audio_path}")
    print(f"Text: {user_text}")
    print("=" * 60)
    print()

    # Test 1: With transcription (transcription_rate=1.0 behavior)
    print("\n--- Test 1: WITH Transcription ---")
    try:
        result = inference.generate_response(
            audio_path=audio_path,
            user_text=user_text,
            include_transcription=True,
            max_new_tokens=256,
            do_sample=True,
            temperature=0.7,
        )

        # Display results
        print(f"\n📝 Assistant Response:")
        print(f"{result['text']}")
        print()
        print(f"📊 Statistics:")
        print(f"  - Generated tokens: {result['num_tokens']}")
        print()

    except Exception as e:
        print(f"\n❌ Error during generation: {e}")
        import traceback
        traceback.print_exc()

    # Test 2: Without transcription (transcription_rate=0.0 behavior)
    print("\n--- Test 2: WITHOUT Transcription (Audio Only) ---")
    try:
        result = inference.generate_response(
            audio_path=audio_path,
            user_text=user_text,  # Still provided but not used
            include_transcription=False,
            max_new_tokens=256,
            do_sample=True,
            temperature=0.7,
        )

        # Display results
        print(f"\n📝 Assistant Response:")
        print(f"{result['text']}")
        print()
        print(f"📊 Statistics:")
        print(f"  - Generated tokens: {result['num_tokens']}")
        print()

    except Exception as e:
        print(f"\n❌ Error during generation: {e}")
        import traceback
        traceback.print_exc()

    print("=" * 60)


if __name__ == "__main__":
    test_inference()
