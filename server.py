#!/usr/bin/env python3
"""FunASR OpenAI-Compatible API Server — Pure CPU version.

默认使用 Qwen3-ASR-1.7B，并支持两阶段热词检索：
第一遍用轻量模型识别 -> 拼音/文本相似度检索 Top-K 热词 ->
第二遍把热词注入 Qwen3-ASR 的 context -> 守卫校验后返回。
"""

import argparse
import json
import logging
import os
import re
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

import uvicorn
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.responses import JSONResponse

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="FunASR STT Server")

DEVICE = "cpu"
MODEL_REGISTRY = {}


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


# Qwen3-ASR 在 CPU 上默认用 fp32；内存紧张时可用 FUNASR_QWEN_DTYPE=bf16 覆盖。
QWEN_DTYPE = os.getenv("FUNASR_QWEN_DTYPE", "fp32")
NCPU = _env_int("FUNASR_NCPU", 0)
HOTWORD_TOP_K = _env_int("FUNASR_HOTWORD_TOP_K", 3)
HOTWORD_MIN_SCORE = _env_float("FUNASR_HOTWORD_MIN_SCORE", 0.45)
HOTWORD_FILE = os.getenv("FUNASR_HOTWORD_FILE", "")

MODEL_CONFIGS = {
    "qwen3-asr": {
        "model": "Qwen/Qwen3-ASR-1.7B",
        "hub": "ms",
        "dtype": QWEN_DTYPE,
        "max_new_tokens": 1024,
        "max_inference_batch_size": 1,
    },
    "qwen3-asr-0.6b": {
        "model": "Qwen/Qwen3-ASR-0.6B",
        "hub": "ms",
        "dtype": QWEN_DTYPE,
        "max_new_tokens": 1024,
        "max_inference_batch_size": 1,
    },
    "sensevoice": {
        "model": "iic/SenseVoiceSmall",
        "vad_model": "fsmn-vad",
        "punc_model": "ct-punc",
        "vad_kwargs": {"max_single_segment_time": 30000},
    },
    "paraformer": {
        "model": "paraformer-zh",
        "vad_model": "fsmn-vad",
        "punc_model": "ct-punc",
    },
    "paraformer-en": {
        "model": "paraformer-en",
        "vad_model": "fsmn-vad",
    },
    "fun-asr-nano": {
        "model": "FunAudioLLM/Fun-ASR-Nano-2512",
        "vad_model": "fsmn-vad",
        "vad_kwargs": {"max_single_segment_time": 30000},
        "trust_remote_code": True,
    },
}

QWEN_MODELS = {"qwen3-asr", "qwen3-asr-0.6b"}
LANGUAGE_MODELS = {"sensevoice", "qwen3-asr", "qwen3-asr-0.6b", "fun-asr-nano"}

_HOTWORD_FILE_CACHE = {"path": None, "mtime": None, "words": []}


def clean_text(text: str) -> str:
    # Remove special tags like <|zh|>, <|NEUTRAL|> and spaced-out variants
    return re.sub(r'<\s*\|[^|]*\|\s*>', '', text).strip()


def split_hotwords(raw: Optional[str]) -> List[str]:
    if not raw:
        return []
    raw = raw.strip()
    if raw.startswith("["):
        try:
            data = json.loads(raw)
            if isinstance(data, list):
                return [str(item).strip() for item in data if str(item).strip()]
        except Exception:
            pass
    parts = re.split(r"[\n,，;；\t]+", raw)
    return [part.strip() for part in parts if part.strip()]


def load_hotword_file(path: str) -> List[str]:
    if not path:
        return []
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        return []
    if _HOTWORD_FILE_CACHE["path"] == path and _HOTWORD_FILE_CACHE["mtime"] == mtime:
        return _HOTWORD_FILE_CACHE["words"]
    try:
        with open(path, "r", encoding="utf-8") as f:
            words = split_hotwords(f.read())
    except OSError as e:
        logger.warning("Failed to read hotword file %s: %s", path, e)
        return []
    _HOTWORD_FILE_CACHE.update(path=path, mtime=mtime, words=words)
    return words


def dedupe(items: List[str]) -> List[str]:
    seen = set()
    out = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


class HotwordRetriever:
    """用拼音 + 文本相似度从热词表中检索 Top-K 候选。"""

    def __init__(self, hotwords: List[str]):
        self.hotwords = hotwords
        self._norm = [self._normalize(h) for h in hotwords]
        self._pinyin = [self._to_pinyin(h) for h in hotwords]

    @staticmethod
    def _normalize(text: str) -> str:
        return re.sub(r"[\s\W_]+", "", text.lower())

    @staticmethod
    def _to_pinyin(text: str) -> str:
        from pypinyin import Style, lazy_pinyin

        return "".join(lazy_pinyin(text, style=Style.NORMAL)).lower()

    def retrieve(self, text: str, top_k: int = 3, min_score: float = 0.45) -> List[str]:
        from rapidfuzz import fuzz

        if not self.hotwords or not text.strip():
            return []

        text_norm = self._normalize(text)
        text_py = self._to_pinyin(text)
        scored = []
        for hw, hw_norm, hw_py in zip(self.hotwords, self._norm, self._pinyin):
            if not hw_norm:
                continue
            py_sim = fuzz.partial_ratio(hw_py, text_py) / 100.0 if hw_py and text_py else 0.0
            txt_sim = fuzz.partial_ratio(hw_norm, text_norm) / 100.0 if hw_norm and text_norm else 0.0
            score = 0.72 * py_sim + 0.28 * txt_sim
            if score >= min_score:
                scored.append((score, hw, hw_py))

        scored.sort(key=lambda x: x[0], reverse=True)

        selected: List[str] = []
        selected_py: List[str] = []
        for _, hw, hw_py in scored:
            # 避免注入发音几乎相同的竞争词。
            if any(fuzz.ratio(hw_py, sp) / 100.0 >= 0.92 for sp in selected_py):
                continue
            selected.append(hw)
            selected_py.append(hw_py)
            if len(selected) >= top_k:
                break
        return selected


def build_context(hotwords: List[str], user_context: Optional[str]) -> str:
    parts = []
    if user_context and user_context.strip():
        parts.append(user_context.strip())
    if hotwords:
        parts.append("热词：" + "、".join(hotwords))
    return "\n".join(parts)


def _has_excessive_repetition(text: str, n: int = 4, max_count: int = 2) -> bool:
    if len(text) < n:
        return False
    counts = {}
    for i in range(len(text) - n + 1):
        gram = text[i:i + n]
        counts[gram] = counts.get(gram, 0) + 1
        if counts[gram] > max_count:
            return True
    return False


def guard_second_pass(first_text: str, second_text: str, hotwords: List[str]) -> Tuple[bool, str]:
    if not second_text.strip():
        return False, "empty"
    if not first_text.strip():
        return True, "first_empty"
    ratio = len(second_text) / max(len(first_text), 1)
    if ratio < 0.5 or ratio > 2.0:
        return False, f"length_ratio={ratio:.2f}"
    for hw in hotwords:
        if hw in first_text and hw not in second_text:
            return False, f"dropped_hotword={hw}"
    if _has_excessive_repetition(second_text):
        return False, "repetition"
    return True, "ok"


def load_model(model_name: str):
    if model_name in MODEL_REGISTRY:
        return MODEL_REGISTRY[model_name]
    if model_name not in MODEL_CONFIGS:
        raise ValueError(
            f"Unknown model: {model_name}. Available: {list(MODEL_CONFIGS.keys())}"
        )
    from funasr import AutoModel

    cfg = MODEL_CONFIGS[model_name].copy()
    cfg["device"] = DEVICE
    cfg["disable_update"] = True
    cfg["ncpu"] = NCPU if NCPU > 0 else min(os.cpu_count() or 4, 16)
    logger.info("Loading model '%s' on device '%s' (ncpu=%s)...", model_name, DEVICE, cfg["ncpu"])
    model = AutoModel(**cfg)
    MODEL_REGISTRY[model_name] = model
    logger.info("Model '%s' loaded successfully.", model_name)
    return model


def _run_generate(
    model_name: str,
    audio_path: str,
    language: Optional[str],
    extra: Optional[dict] = None,
):
    asr_model = load_model(model_name)
    kwargs = {"batch_size": 1}
    if language and model_name in LANGUAGE_MODELS:
        kwargs["language"] = language
    if extra:
        kwargs.update(extra)
    return asr_model.generate(input=audio_path, **kwargs)


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "device": DEVICE,
        "loaded_models": list(MODEL_REGISTRY.keys()),
        "available_models": list(MODEL_CONFIGS.keys()),
    }


@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [
            {"id": name, "object": "model", "ready": name in MODEL_REGISTRY}
            for name in MODEL_CONFIGS
        ],
    }


@app.post("/v1/audio/transcriptions")
async def transcribe(
    file: UploadFile = File(...),
    model: str = Form(default="qwen3-asr"),
    language: Optional[str] = Form(default=None),
    response_format: Optional[str] = Form(default="json"),
    hotwords: Optional[str] = Form(default=None),
    context: Optional[str] = Form(default=None),
    two_pass: bool = Form(default=True),
    first_pass_model: str = Form(default="sensevoice"),
):
    if model not in MODEL_CONFIGS:
        raise HTTPException(
            400, f"Unknown model '{model}'. Available: {list(MODEL_CONFIGS.keys())}"
        )

    hotword_list = dedupe(split_hotwords(hotwords) + load_hotword_file(HOTWORD_FILE))

    if model in QWEN_MODELS and hotword_list and two_pass:
        if first_pass_model not in MODEL_CONFIGS:
            raise HTTPException(
                400,
                f"Unknown first_pass_model '{first_pass_model}'. "
                f"Available: {list(MODEL_CONFIGS.keys())}",
            )
        if first_pass_model == model:
            raise HTTPException(400, "first_pass_model must differ from model")

    suffix = Path(file.filename or "audio.wav").suffix
    if not suffix:
        suffix = ".wav"

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        content = await file.read()
        tmp.write(content)
        tmp.close()

        if model in QWEN_MODELS:
            if hotword_list and two_pass:
                first_result = _run_generate(first_pass_model, tmp.name, None)
                first_text = clean_text(first_result[0]["text"])

                retriever = HotwordRetriever(hotword_list)
                top_hotwords = retriever.retrieve(
                    first_text, top_k=HOTWORD_TOP_K, min_score=HOTWORD_MIN_SCORE
                )
                effective_context = build_context(top_hotwords, context)
                logger.info(
                    "Qwen3-ASR two-pass: first=%s top_hotwords=%s",
                    first_pass_model,
                    top_hotwords,
                )

                second_result = _run_generate(
                    model, tmp.name, language, {"context": effective_context}
                )
                second_text = clean_text(second_result[0]["text"])

                accepted, reason = guard_second_pass(first_text, second_text, top_hotwords)
                if accepted:
                    text = second_text
                    result = second_result
                else:
                    logger.warning(
                        "Second pass rejected (%s); falling back to first pass", reason
                    )
                    text = first_text
                    result = first_result
            else:
                effective_context = build_context(hotword_list, context) if hotword_list else context
                extra = {"context": effective_context} if effective_context else None
                result = _run_generate(model, tmp.name, language, extra)
                text = clean_text(result[0]["text"])
        else:
            extra = {}
            if hotword_list:
                if model == "paraformer":
                    extra["hotword"] = " ".join(hotword_list)
                elif model == "fun-asr-nano":
                    extra["hotwords"] = hotword_list
                elif model == "sensevoice":
                    extra["postprocess_hotwords"] = hotword_list
            result = _run_generate(model, tmp.name, language, extra)
            text = clean_text(result[0]["text"])

        if response_format == "verbose_json":
            segments = []
            for seg in result[0].get("sentence_info", []):
                segments.append(
                    {
                        "start": seg.get("start", 0) / 1000.0,
                        "end": seg.get("end", 0) / 1000.0,
                        "text": clean_text(seg.get("text", "")),
                        "speaker": seg.get("spk"),
                    }
                )
            return JSONResponse(
                {
                    "text": text,
                    "segments": segments,
                    "model": model,
                    "device": DEVICE,
                }
            )
        else:
            return JSONResponse({"text": text})
    except Exception as e:
        logger.exception("Transcription failed")
        raise HTTPException(500, f"Transcription failed: {e}")
    finally:
        try:
            os.unlink(tmp.name)
        except Exception:
            pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--model", default="qwen3-asr")
    args = parser.parse_args()

    global DEVICE
    DEVICE = args.device
    logger.info(
        "Starting FunASR server on %s:%s (device=%s, model=%s)",
        args.host,
        args.port,
        args.device,
        args.model,
    )
    load_model(args.model)
    if args.model in QWEN_MODELS:
        try:
            load_model("sensevoice")
        except Exception:
            logger.exception("Failed to preload first-pass model 'sensevoice'")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
