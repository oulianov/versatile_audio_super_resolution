import contextlib
import gc
import math
import os
import re
from typing import List, Optional

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
import yaml

from audiosr.latent_diffusion.models.ddpm import LatentDiffusion
from audiosr.latent_diffusion.util import get_vits_phoneme_ids_no_padding
from audiosr.utils import (
    default_audioldm_config,
    download_checkpoint,
    lowpass_filtering_prepare_inference,
    normalize_wav,
    pad_wav,
    read_audio_file,
    wav_feature_extraction,
)

RECONSTRUCTION_METHODS = {
    "multiband_ensemble",
    "original_signal",
    "seamless_reconstruction_soft",
}
LONG_AUDIO_METHODS = ("original", "track_prep")
MEL_HOP_SAMPLES = 480


def seed_everything(seed):
    import random

    import numpy as np
    import torch

    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def lowpass_by_downsampling(
    waveform: torch.Tensor,
    sampling_rate: int,
    lowpass_sampling_rate_hz: int,
) -> torch.Tensor:
    lowpass_sampling_rate = int(lowpass_sampling_rate_hz)
    if lowpass_sampling_rate <= 0:
        raise ValueError(
            "lowpass_sampling_rate_hz must be > 0 for AudioSR low-pass preprocessing, "
            f"got {lowpass_sampling_rate_hz!r}"
        )
    if lowpass_sampling_rate >= sampling_rate:
        raise ValueError(
            "lowpass_sampling_rate_hz must be below the model sampling rate "
            f"({sampling_rate}), got {lowpass_sampling_rate}"
        )

    downsampled = torchaudio.functional.resample(
        waveform,
        orig_freq=sampling_rate,
        new_freq=lowpass_sampling_rate,
    )
    filtered = torchaudio.functional.resample(
        downsampled,
        orig_freq=lowpass_sampling_rate,
        new_freq=sampling_rate,
    )

    if filtered.shape[-1] > waveform.shape[-1]:
        filtered = filtered[..., : waveform.shape[-1]]
    elif filtered.shape[-1] < waveform.shape[-1]:
        filtered = F.pad(filtered, (0, waveform.shape[-1] - filtered.shape[-1]))
    return filtered


def text2phoneme(data):
    import audiosr.latent_diffusion.modules.phoneme_encoder.text as text

    return text._clean_text(re.sub(r"<.*?>", "", data), ["english_cleaners2"])


def text_to_filename(text):
    return text.replace(" ", "_").replace("'", "_").replace('"', "_")


def extract_kaldi_fbank_feature(waveform, sampling_rate, log_mel_spec):
    norm_mean = -4.2677393
    norm_std = 4.5689974

    if sampling_rate != 16000:
        waveform_16k = torchaudio.functional.resample(
            waveform, orig_freq=sampling_rate, new_freq=16000
        )
    else:
        waveform_16k = waveform

    waveform_16k = waveform_16k - waveform_16k.mean()
    fbank = torchaudio.compliance.kaldi.fbank(
        waveform_16k,
        htk_compat=True,
        sample_frequency=16000,
        use_energy=False,
        window_type="hanning",
        num_mel_bins=128,
        dither=0.0,
        frame_shift=10,
    )

    TARGET_LEN = log_mel_spec.size(0)

    # cut and pad
    n_frames = fbank.shape[0]
    p = TARGET_LEN - n_frames
    if p > 0:
        m = torch.nn.ZeroPad2d((0, 0, 0, p))
        fbank = m(fbank)
    elif p < 0:
        fbank = fbank[:TARGET_LEN, :]

    fbank = (fbank - norm_mean) / (norm_std * 2)

    return {"ta_kaldi_fbank": fbank}  # [1024, 128]


def make_batch_for_super_resolution(input_file, waveform=None, fbank=None):
    if waveform is None:
        # Original logic if no waveform is provided
        log_mel_spec, stft, waveform, duration, target_frame = read_audio_file(
            input_file
        )
    else:
        # New logic for chunk-based processing
        # We need to replicate the feature extraction from read_audio_file/wav_feature_extraction
        sampling_rate = 48000  # Assuming this is fixed
        duration = waveform.shape[-1] / sampling_rate

        # The original code pads to a multiple of 5.12s. We should do the same for each chunk
        # to match the model's expected input size.
        if duration % 5.12 != 0:
            pad_duration = duration + (5.12 - duration % 5.12)
        else:
            pad_duration = duration

        target_frame = int(pad_duration * 100)

        # Normalize and pad the waveform chunk
        waveform = normalize_wav(waveform)
        waveform = pad_wav(waveform, target_length=int(sampling_rate * pad_duration))

        log_mel_spec, stft = wav_feature_extraction(
            torch.from_numpy(waveform), target_frame
        )

    batch = {
        "waveform": torch.FloatTensor(waveform),
        "stft": torch.FloatTensor(stft),
        "log_mel_spec": torch.FloatTensor(log_mel_spec),
        "sampling_rate": 48000,
    }

    # print(batch["waveform"].size(), batch["stft"].size(), batch["log_mel_spec"].size())

    batch.update(lowpass_filtering_prepare_inference(batch))

    assert "waveform_lowpass" in batch.keys()
    lowpass_mel, lowpass_stft = wav_feature_extraction(
        batch["waveform_lowpass"], target_frame
    )
    batch["lowpass_mel"] = lowpass_mel

    for k in batch.keys():
        if isinstance(batch[k], torch.Tensor):
            batch[k] = torch.FloatTensor(batch[k]).unsqueeze(0)

    return batch, duration


def round_up_duration(duration):
    return int(round(duration / 2.5) + 1) * 2.5


def build_model(
    ckpt_path=None,
    config=None,
    device=None,
    model_name="basic",
    use_safetensors=False,
    compile=False,
    warmup_duration=20.48,
):
    if device is None or device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda:0")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    elif isinstance(device, str):
        device = torch.device(device)

    print("Loading AudioSR: %s" % model_name)
    print("Loading model on %s" % device)

    if ckpt_path is None:
        ckpt_path = download_checkpoint(model_name, use_safetensors=use_safetensors)

    if config is not None:
        assert type(config) is str
        config = yaml.load(open(config, "r"), Loader=yaml.FullLoader)
    else:
        config = default_audioldm_config(model_name)

    config["model"]["params"]["device"] = device
    config["model"]["params"]["use_ema"] = False

    # Initialize on meta device
    print("Initializing model structure...")
    latent_diffusion = LatentDiffusion(**config["model"]["params"])

    # Load weights first
    print(f"Loading weights from {ckpt_path}")
    if ckpt_path.endswith(".safetensors"):
        from safetensors.torch import load_file

        state_dict = load_file(ckpt_path, device="cpu")
        latent_diffusion.load_state_dict(state_dict, strict=False)
    else:
        checkpoint_data = torch.load(ckpt_path, map_location="cpu", mmap=True)
        state_dict = checkpoint_data["state_dict"]
        latent_diffusion.load_state_dict(state_dict, strict=False)

    # Move to target device
    latent_diffusion = latent_diffusion.to(device)
    latent_diffusion.eval()

    # Disable checkpointing for inference
    print("Disabling gradient checkpointing...")
    for module in latent_diffusion.modules():
        if hasattr(module, "checkpoint"):
            setattr(module, "checkpoint", False)
        if hasattr(module, "use_checkpoint"):
            setattr(module, "use_checkpoint", False)

    if compile:
        import time

        print(
            f"\n[AudioSR] Starting model compilation (warmup_duration={warmup_duration}s)..."
        )
        start_comp = time.perf_counter()
        try:
            # UNet compilation
            print("[AudioSR] Compiling UNet...")
            latent_diffusion.model.diffusion_model = torch.compile(
                latent_diffusion.model.diffusion_model
            )

            # Vocoder compilation
            if hasattr(latent_diffusion.first_stage_model, "vocoder"):
                print("[AudioSR] Compiling Vocoder...")
                latent_diffusion.first_stage_model.vocoder = torch.compile(
                    latent_diffusion.first_stage_model.vocoder
                )

            # Warm-up to trigger compilation NOW instead of during the first request
            # IMPORTANT: Duration MUST match the actual inference chunks to avoid re-compilation
            print(
                f"[AudioSR] Running compilation warm-up for {warmup_duration}s chunk..."
            )
            print(
                "[AudioSR] Note: This will take 2-4 minutes on the very first run (populating cache)."
            )

            warmup_start = time.perf_counter()
            with torch.no_grad():
                # Correctly size the dummy wave for the target duration
                dummy_wav = np.zeros((int(48000 * warmup_duration)), dtype=np.float32)
                batch, duration = make_batch_for_super_resolution(
                    None, waveform=dummy_wav
                )
                # Move batch to device
                for k in batch.keys():
                    if isinstance(batch[k], torch.Tensor):
                        batch[k] = batch[k].to(device)

                # Single step is enough to trigger JIT compilation of the UNet and Vocoder
                print("[AudioSR] Triggering first forward pass (JIT compiling)...")
                latent_diffusion.generate_batch(
                    batch,
                    unconditional_guidance_scale=1.0,
                    ddim_steps=1,
                    duration=duration,
                )

            warmup_end = time.perf_counter()
            print(
                f"✓ [AudioSR] Compilation warm-up successful (took {warmup_end - warmup_start:.2f}s)."
            )
            print(
                f"✓ [AudioSR] Total compilation time: {warmup_end - start_comp:.2f}s.\n"
            )
        except Exception as e:
            print(f"✗ [AudioSR] Failed to compile or warm-up model: {e}")
            import traceback

            traceback.print_exc()

    return latent_diffusion


def super_resolution(
    latent_diffusion,
    input_file,
    seed=42,
    ddim_steps=200,
    guidance_scale=3.5,
    latent_t_per_second=12.8,
    config=None,
):
    seed_everything(int(seed))
    waveform = None

    batch, duration = make_batch_for_super_resolution(input_file, waveform=waveform)

    with torch.no_grad():
        waveform = latent_diffusion.generate_batch(
            batch,
            unconditional_guidance_scale=guidance_scale,
            ddim_steps=ddim_steps,
            duration=duration,
        )

    return waveform


def super_resolution_from_waveform(
    latent_diffusion,
    waveform_np,
    seed=42,
    ddim_steps=200,
    guidance_scale=3.5,
):
    """
    Process a single waveform directly without saving to file.

    Args:
        latent_diffusion: The model
        waveform_np: numpy array of shape (samples,) at 48kHz
        seed: Random seed
        ddim_steps: Number of DDIM steps
        guidance_scale: Guidance scale for generation

    Returns:
        Processed waveform as numpy array
    """
    seed_everything(int(seed))

    sampling_rate = 48000
    original_length = len(waveform_np)
    duration = original_length / sampling_rate

    # Pad to multiple of 5.12s
    if duration % 5.12 != 0:
        pad_duration = duration + (5.12 - duration % 5.12)
    else:
        pad_duration = duration

    target_frame = int(pad_duration * 100)

    # Normalize and pad
    waveform = normalize_wav(waveform_np)
    waveform = pad_wav(waveform, target_length=int(sampling_rate * pad_duration))

    # Extract features
    log_mel_spec, stft = wav_feature_extraction(
        torch.from_numpy(waveform), target_frame
    )

    batch = {
        "waveform": torch.FloatTensor(waveform),
        "stft": torch.FloatTensor(stft),
        "log_mel_spec": torch.FloatTensor(log_mel_spec),
        "sampling_rate": sampling_rate,
    }

    batch.update(lowpass_filtering_prepare_inference(batch))

    lowpass_mel, lowpass_stft = wav_feature_extraction(
        batch["waveform_lowpass"], target_frame
    )
    batch["lowpass_mel"] = lowpass_mel

    # Add batch dimension to all tensors
    for k in batch.keys():
        if isinstance(batch[k], torch.Tensor):
            batch[k] = torch.FloatTensor(batch[k]).unsqueeze(0)

    # Process
    with torch.no_grad():
        result = latent_diffusion.generate_batch(
            batch,
            unconditional_guidance_scale=guidance_scale,
            ddim_steps=ddim_steps,
            duration=pad_duration,
        )

    # Convert to numpy and trim to original length
    if isinstance(result, torch.Tensor):
        result = result.cpu().numpy()

    result = np.squeeze(result)
    if len(result) > original_length:
        result = result[:original_length]

    return result


def _prepare_single_waveform_batch(waveform_np, target_duration, sampling_rate=48000):
    """
    Prepare batch tensors for a single waveform chunk.
    All chunks will be padded to target_duration (in seconds).

    Returns:
        batch: dict with tensors (no batch dimension yet)
        original_length: original sample count before padding
    """
    original_length = len(waveform_np)
    target_frame = int(target_duration * 100)
    target_samples = int(target_duration * sampling_rate)

    # Normalize and pad
    waveform = normalize_wav(waveform_np)
    waveform = pad_wav(waveform, target_length=target_samples)

    # Extract features
    log_mel_spec, stft = wav_feature_extraction(
        torch.from_numpy(waveform), target_frame
    )

    batch = {
        "waveform": torch.FloatTensor(waveform),
        "stft": torch.FloatTensor(stft),
        "log_mel_spec": torch.FloatTensor(log_mel_spec),
        "sampling_rate": sampling_rate,
    }

    batch.update(lowpass_filtering_prepare_inference(batch))

    lowpass_mel, lowpass_stft = wav_feature_extraction(
        batch["waveform_lowpass"], target_frame
    )
    batch["lowpass_mel"] = lowpass_mel

    return batch, original_length


def super_resolution_batch(
    latent_diffusion,
    waveforms_list,
    seed=42,
    ddim_steps=200,
    guidance_scale=3.5,
):
    """
    Process multiple waveform chunks in a SINGLE forward pass (true GPU parallelism).

    Args:
        latent_diffusion: The model
        waveforms_list: List of numpy arrays, each shape (samples,) at 48kHz
        seed: Random seed
        ddim_steps: Number of DDIM steps
        guidance_scale: Guidance scale for generation

    Returns:
        List of processed waveforms as numpy arrays (trimmed to original lengths)
    """
    if len(waveforms_list) == 0:
        return []

    seed_everything(int(seed))
    sampling_rate = 48000

    # Find the maximum duration and round up to 5.12s multiple
    max_duration = max(len(w) / sampling_rate for w in waveforms_list)
    if max_duration % 5.12 != 0:
        target_duration = max_duration + (5.12 - max_duration % 5.12)
    else:
        target_duration = max_duration

    print(
        f"[Batch] Processing {len(waveforms_list)} chunks, target_duration={target_duration:.2f}s"
    )

    # Prepare batch for each waveform
    batch_list = []
    original_lengths = []
    for waveform_np in waveforms_list:
        batch, orig_len = _prepare_single_waveform_batch(
            waveform_np, target_duration, sampling_rate
        )
        batch_list.append(batch)
        original_lengths.append(orig_len)

    # Stack all batches along dim=0
    combined_batch = {}
    for key in batch_list[0].keys():
        if isinstance(batch_list[0][key], torch.Tensor):
            # Stack tensors: each has shape [time, ...] or [samples]
            # After stack, shape becomes [batch, time, ...] or [batch, samples]
            tensors = [b[key] for b in batch_list]
            combined_batch[key] = torch.stack(tensors, dim=0)
            print(f"  {key}: {combined_batch[key].shape}")
        else:
            combined_batch[key] = batch_list[0][key]

    # Process all chunks at once
    with torch.no_grad():
        results = latent_diffusion.generate_batch(
            combined_batch,
            unconditional_guidance_scale=guidance_scale,
            ddim_steps=ddim_steps,
            duration=target_duration,
        )

    # Convert results to numpy
    if isinstance(results, torch.Tensor):
        results = results.cpu().numpy()

    # Split results back and trim to original lengths
    output_list = []
    for i, orig_len in enumerate(original_lengths):
        result = results[i]
        result = np.squeeze(result)
        if len(result) > orig_len:
            result = result[:orig_len]
        output_list.append(result)

    return output_list


def assemble_original_signal_low_band(
    generated_audio,
    original_audio,
    cutoff_hz,
    sampling_rate=48000,
    n_fft=2048,
    hop_length=512,
    soft=False,
):
    """
    Keep original low-frequency STFT bins and generated high-frequency bins.

    The cutoff is a hard spectral boundary: bins below cutoff_hz come from the
    original signal, and bins at/above cutoff_hz come from generated_audio.

    With soft, each generated bin's magnitude is capped, per frame and
    channel, at the largest original magnitude in the 500 Hz below cutoff_hz.
    Capped bins keep their phase.
    """
    try:
        cutoff = float(cutoff_hz)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid cutoff_hz={cutoff_hz!r}") from exc

    if cutoff <= 0:
        raise ValueError(f"cutoff_hz must be > 0, got {cutoff_hz!r}")

    generated = (
        torch.from_numpy(generated_audio)
        if isinstance(generated_audio, np.ndarray)
        else generated_audio
    )
    original = (
        torch.from_numpy(original_audio)
        if isinstance(original_audio, np.ndarray)
        else original_audio
    )
    if not isinstance(generated, torch.Tensor) or not isinstance(original, torch.Tensor):
        raise TypeError("generated_audio and original_audio must be torch tensors or numpy arrays")

    input_ndim = generated.ndim
    if generated.ndim == 1:
        generated = generated.unsqueeze(0).unsqueeze(0)
    elif generated.ndim == 2:
        generated = generated.unsqueeze(0)
    elif generated.ndim != 3:
        raise ValueError("generated_audio must have shape [T], [C, T], or [B, C, T]")

    if original.ndim == 1:
        original = original.unsqueeze(0).unsqueeze(0)
    elif original.ndim == 2:
        original = original.unsqueeze(0)
    elif original.ndim != 3:
        raise ValueError("original_audio must have shape [T], [C, T], or [B, C, T]")

    length = int(generated.shape[-1])
    device = generated.device
    dtype = generated.dtype if generated.is_floating_point() else torch.float32
    generated = generated.to(device=device, dtype=dtype)
    original = original.to(device=device, dtype=dtype)

    if original.shape[-1] > length:
        original = original[..., :length]
    elif original.shape[-1] < length:
        original = F.pad(original, (0, length - original.shape[-1]))

    if original.shape[:-1] != generated.shape[:-1]:
        if original.shape[0] == 1 and generated.shape[0] > 1:
            original = original.expand(generated.shape[0], -1, -1)
        if original.shape[1] == 1 and generated.shape[1] > 1:
            original = original.expand(-1, generated.shape[1], -1)
        if original.shape[:-1] != generated.shape[:-1]:
            raise ValueError(
                "original_audio must match generated_audio batch/channel dimensions"
            )

    nyquist = sampling_rate / 2
    if cutoff >= nyquist:
        raise ValueError(
            f"cutoff_hz must be below Nyquist ({nyquist:g}), got {cutoff:g}"
        )
    else:
        freqs = torch.fft.rfftfreq(n_fft, d=1 / sampling_rate).to(device)
        low_bins = freqs < cutoff
        if not bool(low_bins.any()):
            raise ValueError(f"cutoff_hz={cutoff:g} did not select any STFT bins")
        else:
            flat_generated = generated.reshape(-1, length)
            flat_original = original.reshape(-1, length)
            window = torch.hann_window(n_fft, device=device, dtype=dtype)
            # torch.stft centers frames by padding n_fft // 2 samples on both
            # sides. Reflection padding requires that amount to be strictly
            # smaller than the waveform, which is not true for short selected
            # spans. Zero-padding preserves the centered STFT semantics for
            # those spans without manufacturing repeated audio at the edges.
            pad_mode = "constant" if length <= n_fft // 2 else "reflect"
            generated_stft = torch.stft(
                flat_generated,
                n_fft=n_fft,
                hop_length=hop_length,
                window=window,
                pad_mode=pad_mode,
                return_complex=True,
            )
            original_stft = torch.stft(
                flat_original,
                n_fft=n_fft,
                hop_length=hop_length,
                window=window,
                pad_mode=pad_mode,
                return_complex=True,
            )
            if soft:
                reference_bins = low_bins & (freqs >= cutoff - 500)
                ceiling = (
                    original_stft[:, reference_bins, :].abs().amax(dim=1, keepdim=True)
                )
                magnitude = generated_stft[:, ~low_bins, :].abs()
                # Bins already below the ceiling, silent ones included, keep
                # their level.
                gain = (
                    ceiling / magnitude.clamp_min(torch.finfo(magnitude.dtype).tiny)
                ).clamp_max(1)
                generated_stft[:, ~low_bins, :] *= gain
            generated_stft[:, low_bins, :] = original_stft[:, low_bins, :]
            assembled = torch.istft(
                generated_stft,
                n_fft=n_fft,
                hop_length=hop_length,
                window=window,
                length=length,
            ).reshape_as(generated)

    if input_ndim == 1:
        return assembled.squeeze(0).squeeze(0)
    if input_ndim == 2:
        return assembled.squeeze(0)
    return assembled


def _super_resolve_independent_chunks(
    latent_diffusion,
    waveform,
    sr,
    chunk_duration_s,
    overlap_duration_s,
    ddim_steps,
    guidance_scale,
    ode_steps=None,
):
    """Super-resolve each chunk on its own and crossfade the overlaps.

    Every chunk is normalized, low-passed and sampled from its own noise, with
    DDIM or, when ode_steps is set, the probability-flow ODE.
    """
    # 2. Define chunk and overlap sizes in samples
    chunk_samples = int(chunk_duration_s * sr)
    overlap_samples = int(overlap_duration_s * sr)
    step_samples = chunk_samples - overlap_samples
    total_samples = waveform.shape[2]

    # Create a buffer for the final output
    final_waveform = torch.zeros_like(waveform)
    # Create a buffer to track overlap contributions for normalization
    overlap_contribution_map = torch.zeros_like(waveform)

    # 3. Create a linear fade-in/fade-out window for cross-fading
    fade_window = torch.hann_window(2 * overlap_samples, periodic=False)
    fade_in = fade_window[:overlap_samples]
    fade_out = fade_window[overlap_samples:]

    # 4. Iterate over chunks
    for start_sample in range(0, total_samples, step_samples):
        end_sample = start_sample + chunk_samples

        # Get the current chunk
        chunk_waveform = waveform[:, :, start_sample:end_sample]

        # *** NEW: Record the original peak amplitude of the chunk ***
        # Add a small epsilon to avoid division by zero for silent chunks
        original_peak = torch.max(torch.abs(chunk_waveform)) + 1e-8

        # Pad the last chunk if it's shorter than chunk_samples
        current_chunk_len = chunk_waveform.shape[2]
        if current_chunk_len < chunk_samples:
            padding_needed = chunk_samples - current_chunk_len
            chunk_waveform = F.pad(chunk_waveform, (0, padding_needed))

        print(
            f"Processing chunk from {start_sample / sr:.2f}s to {end_sample / sr:.2f}s"
        )

        # --- This part replaces the original `super_resolution` logic ---
        # Prepare batch from the waveform chunk directly
        batch, duration = make_batch_for_super_resolution(
            None, waveform=chunk_waveform.squeeze(0).numpy()
        )

        with torch.no_grad():
            # Use autocast if device is cuda or cpu. MPS autocast is limited.
            # Robustly get the device type
            try:
                device_obj = getattr(
                    latent_diffusion,
                    "device",
                    next(latent_diffusion.parameters()).device,
                )
                if isinstance(device_obj, str):
                    device_obj = torch.device(device_obj)
                autocast_device = (
                    "cuda"
                    if device_obj.type == "cuda"
                    else ("cpu" if device_obj.type == "cpu" else None)
                )
            except Exception:
                autocast_device = None

            if autocast_device:
                with torch.autocast(device_type=autocast_device):
                    # Run inference on the single chunk
                    processed_chunk = latent_diffusion.generate_batch(
                        batch,
                        unconditional_guidance_scale=guidance_scale,
                        ddim_steps=ddim_steps,
                        duration=duration,
                        ode_steps=ode_steps,
                    )
            else:
                # Run inference on the single chunk
                processed_chunk = latent_diffusion.generate_batch(
                    batch,
                    unconditional_guidance_scale=guidance_scale,
                    ddim_steps=ddim_steps,
                    duration=duration,
                    ode_steps=ode_steps,
                )

        # Ensure the processed chunk is a tensor
        if isinstance(processed_chunk, np.ndarray):
            processed_chunk = torch.from_numpy(processed_chunk)

        # Trim padding from the last chunk if necessary
        processed_chunk = processed_chunk[:, :, :current_chunk_len]

        # *** NEW: Rescale the output chunk to match the original peak volume ***
        processed_peak = torch.max(torch.abs(processed_chunk)) + 1e-8
        # Apply the scaling factor
        processed_chunk = (processed_chunk / processed_peak) * original_peak

        # 5. Apply cross-fading window to the overlap regions
        # The very first chunk has no left overlap to fade in
        if start_sample > 0:
            processed_chunk[:, :, :overlap_samples] *= fade_in

        # The very last chunk has no right overlap to fade out
        if end_sample < total_samples:
            processed_chunk[:, :, -overlap_samples:] *= fade_out

        # 6. Add the processed chunk to the final waveform (Overlap-Add)
        final_waveform[:, :, start_sample:end_sample] += processed_chunk.to(
            final_waveform.device
        )

        # Update the contribution map for normalization
        window_contribution = torch.ones(current_chunk_len)
        if start_sample > 0:
            window_contribution[:overlap_samples] = fade_in
        if end_sample < total_samples:
            window_contribution[-overlap_samples:] = fade_out
        overlap_contribution_map[:, :, start_sample:end_sample] += (
            window_contribution.to(overlap_contribution_map.device)
        )

        # Clean up memory - removed empty_cache/gc as they are slow
        del batch, processed_chunk

        # A chunk that reaches the end already covers what a further start would
        # hold, which lies entirely inside this chunk's overlap.
        if end_sample >= total_samples:
            break

    # 7. Normalize the overlapping regions
    # Avoid division by zero in non-overlapping parts
    overlap_contribution_map[overlap_contribution_map == 0] = 1.0
    final_waveform /= overlap_contribution_map

    return final_waveform


def window_starts(total_length: int, window_length: int, stride: int) -> List[int]:
    """Starts of equal windows, stride apart, that cover total_length.

    The last window may run past the end; callers pad to starts[-1] + window_length.
    """
    if total_length <= window_length:
        return [0]
    count = math.ceil((total_length - window_length) / stride) + 1
    return [index * stride for index in range(count)]


def window_merge_weights(
    starts: List[int], window_length: int, crossfade: Optional[int] = None
) -> torch.Tensor:
    """Per-window weights that crossfade linearly across each overlap.

    With a crossfade shorter than an overlap, the ramp covers the middle
    crossfade positions of the overlap and each side of it belongs to the
    nearer window. Each overlap's two weights sum to one, so dividing by the
    weight sum gives every position a convex combination of its windows.
    """
    weights = torch.ones(len(starts), window_length)
    for index in range(1, len(starts)):
        overlap = starts[index - 1] + window_length - starts[index]
        if overlap <= 0:
            continue
        ramp = overlap if crossfade is None else max(1, min(crossfade, overlap))
        lead = (overlap - ramp) // 2
        rising = torch.ones(overlap)
        rising[:lead] = 0
        rising[lead : lead + ramp] = torch.linspace(0, 1, ramp + 2)[1:-1]
        weights[index, :overlap] *= rising
        weights[index - 1, window_length - overlap :] *= 1 - rising
    return weights


def overlap_add(
    windows: torch.Tensor,
    starts: List[int],
    weights: torch.Tensor,
    total_length: int,
    time_dim: int,
) -> torch.Tensor:
    """Merge windows (N, ...) placed at starts along time_dim of each window."""
    shape = list(windows.shape[1:])
    shape[time_dim] = total_length
    merged = windows.new_zeros(shape)
    norm = windows.new_zeros(total_length)
    view = [1] * len(shape)
    view[time_dim] = -1
    for window, start, weight in zip(windows, starts, weights):
        length = weight.numel()
        merged.narrow(time_dim, start, length).add_(window * weight.view(view))
        norm[start : start + length] += weight
    return merged / norm.view(view)


def track_chunk_starts(
    total_samples: int, window_samples: int, overlap_samples: int
) -> List[int]:
    """Chunk starts that overlap by at least overlap_samples and start on mel
    frames, so each chunk takes its slice of the track's mel spectrogram.

    The last chunk ends at the end of the track, give or take one mel hop,
    instead of running into silence.
    """
    stride = (window_samples - overlap_samples) // MEL_HOP_SAMPLES * MEL_HOP_SAMPLES
    starts = window_starts(total_samples, window_samples, stride)
    if len(starts) > 1:
        starts[-1] = (
            -(-(total_samples - window_samples) // MEL_HOP_SAMPLES) * MEL_HOP_SAMPLES
        )
    return starts


def _autocast_for(latent_diffusion):
    device = next(latent_diffusion.parameters()).device
    if device.type == "cuda":
        return torch.autocast(device_type="cuda")
    return contextlib.nullcontext()


def _prepare_track(latent_diffusion, track, sr, starts, window_samples):
    """Normalize, low-pass and find the low-band cutoff once for the whole track.

    Returns the low-passed track (zero-padded to cover every window), the
    cutoff mel bin and each window's slice of the low-passed mel spectrogram,
    the model's conditioning input.
    """
    canvas_samples = starts[-1] + window_samples
    normalized = np.zeros((1, canvas_samples), dtype=np.float32)
    normalized[0, : track.shape[-1]] = normalize_wav(track)
    canvas_mel_frames = canvas_samples // MEL_HOP_SAMPLES
    _, canvas_stft = wav_feature_extraction(
        torch.from_numpy(normalized), canvas_mel_frames
    )
    lowpassed = (
        lowpass_filtering_prepare_inference(
            {
                "waveform": torch.from_numpy(normalized),
                "stft": canvas_stft,
                "sampling_rate": sr,
            }
        )["waveform_lowpass"]
        .numpy()
        .astype(np.float32)
    )
    lowpass_mel, _ = wav_feature_extraction(
        torch.from_numpy(lowpassed), canvas_mel_frames
    )
    cutoff_bin = latent_diffusion._locate_cutoff_freq(torch.exp(lowpass_mel))
    window_frames = window_samples // MEL_HOP_SAMPLES
    window_mels = torch.stack(
        [lowpass_mel[start // MEL_HOP_SAMPLES :][:window_frames] for start in starts]
    )
    return lowpassed, cutoff_bin, window_mels


def _window_conditioning(latent_diffusion, window_mels, guidance_scale):
    """The conditioning of LatentDiffusion.get_input for each window's low-passed
    mel, and the unconditional conditioning when guidance is on.

    Unlike get_input, this does not encode the full-band target, which
    inference never uses.
    """
    inputs = {"lowpass_mel": window_mels.to(latent_diffusion.device)}
    cond = {}
    for key, metadata in latent_diffusion.cond_stage_model_metadata.items():
        if key in cond:
            continue
        c = latent_diffusion.get_learned_conditioning(
            inputs[metadata["cond_stage_key"]], key=key, unconditional_cfg=False
        )
        if isinstance(c, dict):
            cond.update(c)
        else:
            cond[key] = c
    cond = latent_diffusion.filter_useful_cond_dict(cond)
    uncond = None
    if guidance_scale != 1.0:
        uncond = {
            key: latent_diffusion.cond_stage_models[
                metadata["model_idx"]
            ].get_unconditional_condition(len(window_mels))
            for key, metadata in latent_diffusion.cond_stage_model_metadata.items()
        }
    return cond, uncond


def _decode_and_merge(
    latent_diffusion,
    latents,
    window_mels,
    starts,
    window_samples,
    crossfade_samples,
    cutoff_bin,
    lowpassed,
    total_samples,
    original_peak,
    window_batch_size,
):
    """Decode window latents, crossfade them and finish the track once.

    The low mel band below the track's cutoff comes from the low-passed input,
    the windows crossfade over crossfade_samples, the low band is replaced once
    over the whole track, and one gain brings the track back to the input peak.
    """
    device = next(latent_diffusion.parameters()).device
    audio_windows = []
    for low in range(0, len(starts), window_batch_size):
        high = min(low + window_batch_size, len(starts))
        with _autocast_for(latent_diffusion):
            mel = latent_diffusion.decode_first_stage(latents[low:high])
            low_mels = window_mels[low:high].unsqueeze(1).to(mel)
            mel[..., :cutoff_bin] = low_mels[..., :cutoff_bin]
            audio = latent_diffusion.mel_spectrogram_to_waveform(mel, save=False)
        audio_windows.append(torch.from_numpy(audio).float()[:, 0, :window_samples])

    merged_audio = overlap_add(
        torch.cat(audio_windows),
        starts,
        window_merge_weights(starts, window_samples, crossfade=crossfade_samples),
        lowpassed.shape[-1],
        0,
    )
    merged_audio = latent_diffusion.postprocessing(
        merged_audio.view(1, 1, -1).to(device),
        torch.from_numpy(lowpassed).view(1, 1, -1).to(device),
    )
    final_waveform = merged_audio[0, 0, :total_samples].float().cpu()
    final_waveform = final_waveform - final_waveform.mean()
    final_waveform = final_waveform / (final_waveform.abs().max() + 1e-8)
    return (final_waveform * original_peak).view(1, 1, -1)


def _super_resolve_track_prepared_chunks(
    latent_diffusion,
    waveform,
    sr,
    chunk_duration_s,
    overlap_duration_s,
    ddim_steps,
    guidance_scale,
    window_batch_size,
    ode_steps=None,
):
    """Independent chunks with the track prepared once.

    Each chunk is sampled from its own noise with the model's own sampler (DDIM,
    or the probability-flow ODE when ode_steps is set), as in "original", but
    normalization, low-pass, cutoff, low-band replacement and gain are computed
    once for the whole track, and the last chunk ends at the end of the track
    instead of running into silence.
    """
    track = waveform[0, 0].cpu().numpy()
    total_samples = track.shape[-1]
    original_peak = float(np.max(np.abs(track))) + 1e-8
    window_samples = round(chunk_duration_s * sr)
    overlap_samples = round(overlap_duration_s * sr)
    starts = track_chunk_starts(total_samples, window_samples, overlap_samples)

    lowpassed, cutoff_bin, window_mels = _prepare_track(
        latent_diffusion, track, sr, starts, window_samples
    )
    concat_keys = latent_diffusion.model.concat_keys
    if not concat_keys:
        raise ValueError("AudioSR conditioning has no concat input to size the latent.")
    latents = []
    with torch.no_grad():
        for low in range(0, len(starts), window_batch_size):
            mels = window_mels[low : low + window_batch_size]
            with _autocast_for(latent_diffusion):
                cond, uncond = _window_conditioning(
                    latent_diffusion, mels, guidance_scale
                )
                latent_diffusion.latent_t_size = cond[concat_keys[0]].shape[-2]
                samples, _ = latent_diffusion.sample_log(
                    cond=cond,
                    batch_size=len(mels),
                    ddim=True,
                    ddim_steps=ddim_steps,
                    eta=1.0,
                    unconditional_guidance_scale=guidance_scale,
                    unconditional_conditioning=uncond,
                    ode_steps=ode_steps,
                )
            latents.append(samples.float())
        return _decode_and_merge(
            latent_diffusion,
            torch.cat(latents),
            window_mels,
            starts,
            window_samples,
            overlap_samples,
            cutoff_bin,
            lowpassed,
            total_samples,
            original_peak,
            window_batch_size,
        )


def super_resolution_long_audio(
    latent_diffusion,
    input_file,
    seed=42,
    ddim_steps=200,
    guidance_scale=3.5,
    chunk_duration_s=15,
    overlap_duration_s=2,
    reconstruction_method="multiband_ensemble",
    frequency_cutoff_hz: Optional[int] = None,
    input_lowpass_sample_rate_hz: Optional[int] = None,
    long_audio_method: str = "original",
    ode_steps: Optional[int] = None,
    window_batch_size: int = 2,
):
    """
    Processes a long audio file in chunks of chunk_duration_s that crossfade
    over overlap_duration_s. long_audio_method chooses how they are prepared:

    - "original": each chunk is normalized, low-passed and given its low-band
      cutoff and gain on its own.
    - "track_prep": normalization, low-pass, cutoff, low-band replacement and
      gain are computed once for the whole track, the last chunk ends at the
      end of the track, and window_batch_size chunks go through the model at
      once.

    Every chunk is sampled from its own noise, with DDIM steps or, when
    ode_steps is set, that many midpoint steps of the probability-flow ODE
    (two model evaluations each).

    With reconstruction_method='original_signal', the model input is first low-passed by
    downsampling to input_lowpass_sample_rate_hz and resampling back to 48 kHz. The final
    output then uses the original signal below frequency_cutoff_hz and the generated signal
    above it. 'seamless_reconstruction_soft' does the same and caps each generated bin, per
    frame, at the loudest original bin in the 500 Hz below frequency_cutoff_hz.
    """

    seed_everything(int(seed))

    if long_audio_method not in LONG_AUDIO_METHODS:
        raise ValueError(
            f"Unsupported long_audio_method={long_audio_method!r}. "
            f"Supported methods: {list(LONG_AUDIO_METHODS)}"
        )
    if reconstruction_method not in RECONSTRUCTION_METHODS:
        raise ValueError(
            f"Unsupported reconstruction_method={reconstruction_method!r}. "
            f"Supported methods: {sorted(RECONSTRUCTION_METHODS)}"
        )
    source_low_band = reconstruction_method != "multiband_ensemble"
    if source_low_band and frequency_cutoff_hz is None:
        raise ValueError(
            "frequency_cutoff_hz is required when "
            f"reconstruction_method={reconstruction_method!r}."
        )
    if source_low_band and input_lowpass_sample_rate_hz is None:
        raise ValueError(
            "input_lowpass_sample_rate_hz is required when "
            f"reconstruction_method={reconstruction_method!r}."
        )

    if chunk_duration_s <= overlap_duration_s:
        raise ValueError("Chunk duration must be greater than overlap duration.")

    # 1. Load the entire audio file once
    # Use soundfile directly to avoid torchcodec issues in newer torchaudio versions
    waveform_np, sr = sf.read(input_file, dtype="float32")
    # soundfile returns (samples, channels), convert to (channels, samples) tensor
    if waveform_np.ndim == 1:
        waveform = torch.from_numpy(waveform_np).unsqueeze(0)
    else:
        waveform = torch.from_numpy(waveform_np.T)

    # Resample to 48000 Hz
    if sr != 48000:
        resampler = torchaudio.transforms.Resample(sr, 48000)
        waveform = resampler(waveform)
        sr = 48000

    # Ensure waveform is mono for processing
    if waveform.shape[0] > 1:
        waveform = torch.mean(waveform, dim=0, keepdim=True)

    original_waveform_48k = waveform.clone()
    if source_low_band:
        if input_lowpass_sample_rate_hz / 2 >= frequency_cutoff_hz:
            raise ValueError(
                "input_lowpass_sample_rate_hz must have Nyquist below "
                f"frequency_cutoff_hz={frequency_cutoff_hz}, got "
                f"{input_lowpass_sample_rate_hz}"
            )
        waveform = lowpass_by_downsampling(waveform, sr, input_lowpass_sample_rate_hz)
    waveform = waveform.unsqueeze(0)  # Add a batch dimension

    if long_audio_method == "track_prep":
        final_waveform = _super_resolve_track_prepared_chunks(
            latent_diffusion,
            waveform,
            sr,
            chunk_duration_s,
            overlap_duration_s,
            ddim_steps,
            guidance_scale,
            window_batch_size,
            ode_steps=ode_steps,
        )
    else:
        final_waveform = _super_resolve_independent_chunks(
            latent_diffusion,
            waveform,
            sr,
            chunk_duration_s,
            overlap_duration_s,
            ddim_steps,
            guidance_scale,
            ode_steps=ode_steps,
        )

    if source_low_band:
        final_waveform = assemble_original_signal_low_band(
            final_waveform,
            original_waveform_48k.unsqueeze(0),
            frequency_cutoff_hz,
            sampling_rate=sr,
            soft=reconstruction_method == "seamless_reconstruction_soft",
        )

    # Clamp the final output to avoid clipping
    final_waveform = torch.clamp(final_waveform, -1.0, 1.0)

    return final_waveform.squeeze(0)  # Remove batch dimension before saving
