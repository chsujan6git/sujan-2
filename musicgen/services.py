 # musicsite/musicgen/services.py
# -----------------------------------------------------------------------------
# Safe, CPU-only services for:
#   - Text analysis → emotions, sentiment, optional Spotify track search
#   - Music generation with MusicGen (CPU)
#
# Notes:
#   * Avoids SDPA/meta-tensor paths by forcing eager attention on CPU.
#   * Robust handling of HuggingFace pipeline outputs (lists/dicts).
#   * Spotify search is optional and wrapped in try/except.
# -----------------------------------------------------------------------------

from __future__ import annotations
import os
import io
import json
import warnings
from typing import Any, Dict, List, Tuple

import numpy as np
import soundfile as sf

# ---- Environment toggles (MUST be set before importing torch/transformers) ----
os.environ.setdefault("PYTORCH_SDP_BACKEND", "math")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("ACCELERATE_USE_FSDP", "false")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

# Optional: quiet some noisy libs
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# ---- Optional Spotify availability ------------------------------------------------
try:
    import spotipy
    from spotipy.oauth2 import SpotifyClientCredentials
    HAS_SPOTIFY = True
except Exception:
    HAS_SPOTIFY = False

# ---- Lazy import holders ----------------------------------------------------------
_TORCH = None
_TRANSFORMERS = None  # (AutoProcessor, MusicgenForConditionalGeneration, pipeline)

# ---- Singletons / caches ----------------------------------------------------------
_EMOTION_PIPE = None
_SENT_PIPE = None
_PROCESSOR = None
_MODEL = None
_DEVICE = None


# =============================================================================
# Internals
# =============================================================================

def _lazy_imports():
    """
    Import torch and transformers once, safely, and configure for CPU use.
    Returns:
        torch, (AutoProcessor, MusicgenForConditionalGeneration, pipeline)
    """
    global _TORCH, _TRANSFORMERS
    if _TORCH is None or _TRANSFORMERS is None:
        import torch  # noqa: WPS433
        from transformers import (  # noqa: WPS433
            AutoProcessor,
            MusicgenForConditionalGeneration,
            pipeline,
        )
        _TORCH = torch
        _TRANSFORMERS = (AutoProcessor, MusicgenForConditionalGeneration, pipeline)
        try:
            # Limit CPU thread usage to avoid high contention on small machines
            _TORCH.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
        except Exception:
            pass
    return _TORCH, _TRANSFORMERS


def _safe_pipeline(task: str, model_id: str, *, top_k=None):
    """
    Build a CPU-only, eager-attention pipeline (no SDPA, no meta tensors).
    """
    torch, (_, __, pipeline) = _lazy_imports()
    return pipeline(
        task,
        model=model_id,
        device=-1,  # force CPU
        top_k=top_k,  # `None` => return all scores
        model_kwargs={
            "attn_implementation": "eager",
            "torch_dtype": torch.float32,
        },
        trust_remote_code=False,
    )


def _get_emotion_pipe():
    """
    Multi-class emotion classifier.
    Primary: j-hartmann/emotion-english-distilroberta-base
    Fallback: bhadresh-savani/distilbert-base-uncased-emotion
    """
    global _EMOTION_PIPE
    if _EMOTION_PIPE is not None:
        return _EMOTION_PIPE
    try:
        _EMOTION_PIPE = _safe_pipeline(
            "text-classification",
            "j-hartmann/emotion-english-distilroberta-base",
            top_k=None,  # return all scores
        )
    except Exception:
        _EMOTION_PIPE = _safe_pipeline(
            "text-classification",
            "bhadresh-savani/distilbert-base-uncased-emotion",
            top_k=None,
        )
    return _EMOTION_PIPE


def _get_sent_pipe():
    """
    Binary sentiment classifier.
    Primary: distilbert-base-uncased-finetuned-sst-2-english
    Fallback: siebert/sentiment-roberta-large-english
    """
    global _SENT_PIPE
    if _SENT_PIPE is not None:
        return _SENT_PIPE
    try:
        _SENT_PIPE = _safe_pipeline(
            "text-classification",
            "distilbert-base-uncased-finetuned-sst-2-english",
            top_k=1,
        )
    except Exception:
        _SENT_PIPE = _safe_pipeline(
            "text-classification",
            "siebert/sentiment-roberta-large-english",
            top_k=1,
        )
    return _SENT_PIPE


def _normalize_hf_list_of_dicts(out: Any) -> List[Dict[str, Any]]:
    """
    Some HF pipelines may return nested shapes; we standardize to list[dict].
    """
    if isinstance(out, list):
        if out and isinstance(out[0], dict) and "label" in out[0]:
            return out  # already list of dicts
        # Sometimes returns list[list[dict]] when top_k is used differently
        if out and isinstance(out[0], list) and out[0] and isinstance(out[0][0], dict):
            return out[0]
    if isinstance(out, dict):
        return [out]
    return []


# =============================================================================
# Public: Text Analysis
# =============================================================================

def analyze_prompt(prompt: str, do_spotify: bool = True) -> Dict[str, Any]:
    """
    Analyze text to extract:
      - top_moods: list[(label, score)]
      - multi_moods: list[(label, score)]
      - sentiment_label: str ('positive'/'negative'/...)
      - sentiment_score: float
      - spotify_tracks: list[ {name, artists, preview_url, spotify_url} ]

    The Spotify section runs only if SPOTIPY_CLIENT_ID/SECRET are set.
    """
    # ---------- Emotions (multi-class) ----------
    emo_pipe = _get_emotion_pipe()
    raw_emo = emo_pipe(prompt)
    emo_list = _normalize_hf_list_of_dicts(raw_emo)

    # Sort by score desc
    emo_sorted = sorted(emo_list, key=lambda x: float(x.get("score", 0.0)), reverse=True)

    # Map base emotions to 'mood' buckets
    mood_map = {
        "joy": "joy",
        "neutral": "relaxed",
        "anger": "angry",
        "sadness": "sad",
        "disgust": "melancholic",
        "fear": "melancholic",
        "surprise": "energetic",
    }

    top_moods: List[Tuple[str, float]] = []
    for item in emo_sorted[:3]:
        raw_label = str(item.get("label", "unknown")).lower()
        mapped = mood_map.get(raw_label, raw_label)
        top_moods.append((mapped, float(item.get("score", 0.0))))

    multi_moods: List[Tuple[str, float]] = []
    for item in emo_sorted:
        raw_label = str(item.get("label", "unknown")).lower()
        mapped = mood_map.get(raw_label, raw_label)
        sc = float(item.get("score", 0.0))
        if sc >= 0.30:
            multi_moods.append((mapped, sc))

    # Ensure we return at least 1-2 moods
    if not multi_moods and emo_sorted:
        raw0 = str(emo_sorted[0].get("label", "unknown")).lower()
        raw1 = str(emo_sorted[1].get("label", "unknown")).lower() if len(emo_sorted) > 1 else None
        multi_moods = [(mood_map.get(raw0, raw0), float(emo_sorted[0].get("score", 0.0)))]
        if raw1:
            multi_moods.append((mood_map.get(raw1, raw1), float(emo_sorted[1].get("score", 0.0))))

    # ---------- Sentiment (binary) ----------
    sent_pipe = _get_sent_pipe()
    raw_sent = sent_pipe(prompt)

    # Normalize: list[dict] → dict
    if isinstance(raw_sent, list) and raw_sent:
        sres = raw_sent[0]
    elif isinstance(raw_sent, dict):
        sres = raw_sent
    else:
        sres = {"label": "unknown", "score": 0.0}

    # Handle label aliases
    label_raw = str(sres.get("label", "unknown")).upper()
    label_map = {
        "LABEL_0": "NEGATIVE",  # sometimes returned by SST-2 variants
        "LABEL_1": "POSITIVE",
    }
    label_final = label_map.get(label_raw, label_raw).lower()

    if label_final in ("positive", "labels_positive", "pos"):
        sentiment_label = "positive"
    elif label_final in ("negative", "labels_negative", "neg"):
        sentiment_label = "negative"
    else:
        sentiment_label = label_final  # 'neutral' or 'unknown' etc.

    sentiment_score = float(sres.get("score", 0.0))

    # ---------- Spotify (optional) ----------
    tracks: List[Dict[str, str]] = []
    if do_spotify and HAS_SPOTIFY:
        cid = os.environ.get("SPOTIPY_CLIENT_ID")
        csc = os.environ.get("SPOTIPY_CLIENT_SECRET")
        if cid and csc:
            try:
                auth = SpotifyClientCredentials(client_id=cid, client_secret=csc)
                sp = spotipy.Spotify(auth_manager=auth, requests_timeout=10, retries=1)
                # Use prompt directly; you can prepend mood/language from above if you want
                results = sp.search(q=prompt, type="track", limit=5)
                for item in (results.get("tracks") or {}).get("items", []):
                    tracks.append({
                        "name": item.get("name"),
                        "artists": ", ".join(a.get("name") for a in item.get("artists") or []),
                        "preview_url": item.get("preview_url"),
                        "spotify_url": (item.get("external_urls") or {}).get("spotify"),
                    })
            except Exception:
                # Keep UI responsive even if Spotify lookup fails
                pass

    return {
        "top_moods": top_moods,
        "multi_moods": multi_moods,
        "sentiment_label": sentiment_label,
        "sentiment_score": sentiment_score,
        "spotify_tracks": tracks,
    }


# =============================================================================
# Public: Music Generation
# =============================================================================

def _get_musicgen(model_name: str = "facebook/musicgen-small", torch_dtype=None):
    """
    Load MusicGen once on CPU with eager attention.
    """
    global _PROCESSOR, _MODEL, _DEVICE
    if _PROCESSOR is not None and _MODEL is not None:
        return _PROCESSOR, _MODEL, _DEVICE

    torch, (AutoProcessor, MusicgenForConditionalGeneration, _) = _lazy_imports()

    # dtype selection
    dtype = None
    if isinstance(torch_dtype, str):
        s = torch_dtype.lower()
        if s == "float16":
            dtype = torch.float16
        elif s == "bfloat16":
            dtype = torch.bfloat16
        elif s == "float32":
            dtype = torch.float32
    elif torch_dtype is not None:
        dtype = torch_dtype

    _DEVICE = "cpu"
    _PROCESSOR = AutoProcessor.from_pretrained(model_name)
    _MODEL = MusicgenForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=(dtype or _TORCH.float32 if _TORCH else None),
        attn_implementation="eager",
    )
    _MODEL.to(_DEVICE)
    _MODEL.eval()
    return _PROCESSOR, _MODEL, _DEVICE


def generate_audio(
    prompt: str,
    duration: int = 15,
    model_name: str = "facebook/musicgen-small",
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = 0.95,
    guidance_scale: float = 3.0,
    seed: int | None = None,
    torch_dtype=None,
):
    """
    Generate short WAV audio bytes from a text prompt with MusicGen (CPU).
    Returns: (buffer, sample_rate, metadata_dict)
    """
    torch, _ = _lazy_imports()
    processor, model, device = _get_musicgen(model_name, torch_dtype)

    if seed is not None:
        torch.manual_seed(seed)

    # Rough, safe token budget on CPU
    max_new_tokens = int(max(2, duration) * 50)  # ~20 ms/token heuristic

    inputs = processor(text=[prompt], padding=True, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": True,
        "temperature": float(temperature),
        "guidance_scale": float(guidance_scale),
    }
    if top_k is not None:
        gen_kwargs["top_k"] = int(top_k)
    if top_p is not None:
        gen_kwargs["top_p"] = float(top_p)

    with torch.no_grad():
        audio = model.generate(**inputs, **gen_kwargs)

    # audio: (batch, channels, length) or similar -> take first
    audio_np = audio[0].detach().cpu().float().numpy()
    if audio_np.ndim == 1:  # (length,) → (1, length)
        audio_np = audio_np[None, :]

    # Normalize peak
    peak = float(np.max(np.abs(audio_np))) if audio_np.size else 0.0
    if peak > 0:
        audio_np = audio_np / peak

    # sampling rate from processor
    sr = getattr(getattr(processor, "feature_extractor", None), "sampling_rate", 32000)

    # Convert to (length, channels)
    audio_to_save = audio_np.T if audio_np.shape[0] in (1, 2) else audio_np

    buf = io.BytesIO()
    sf.write(buf, audio_to_save, samplerate=sr, format="WAV")
    buf.seek(0)

    metadata = {
        "prompt": prompt,
        "duration_s": int(duration),
        "model_name": model_name,
        "temperature": float(temperature),
        "top_k": int(top_k) if top_k is not None else None,
        "top_p": float(top_p) if top_p is not None else None,
        "guidance_scale": float(guidance_scale),
        "seed": int(seed) if seed is not None else None,
    }
    return buf, sr, metadata
