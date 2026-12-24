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
from functools import lru_cache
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
HOTWORD_MIN_SCORE = _env_float("FUNASR_HOTWORD_MIN_SCORE", 0.8)
# 词频达到该阈值的词视为常用词，命中后不主动注入热词，避免把日常用语改成热词。
HOTWORD_COMMON_WORD_FREQ = _env_int("FUNASR_HOTWORD_COMMON_WORD_FREQ", 20)
# 仅记录命中候选、不实际注入，用于观察真实流量下的误报情况。
HOTWORD_DRY_RUN = os.getenv("FUNASR_HOTWORD_DRY_RUN", "0").lower() in (
    "1",
    "true",
    "yes",
    "on",
)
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


def _normalize_text(text: str) -> str:
    return re.sub(r"[\s\W_]+", "", text.lower())


@lru_cache(maxsize=8192)
def _char_pinyin(ch: str) -> Tuple[str, Optional[str], str]:
    if "\u4e00" <= ch <= "\u9fff":
        from pypinyin import Style, lazy_pinyin

        initial = lazy_pinyin(ch, style=Style.INITIALS, strict=False)[0].lower()
        final = lazy_pinyin(ch, style=Style.FINALS, strict=False)[0].lower()
        raw = lazy_pinyin(ch, style=Style.TONE3, neutral_tone_with_five=True)[0].lower()
        tone = raw[-1] if raw and raw[-1] in "12345" else ""
        return initial, final, tone
    return ch, None, ""


_COMMON_WORD_FREQ = None


def _common_word_freq():
    global _COMMON_WORD_FREQ
    if _COMMON_WORD_FREQ is None:
        try:
            import jieba

            jieba.initialize()
            _COMMON_WORD_FREQ = jieba.dt.FREQ
        except Exception as e:
            logger.warning("Failed to load jieba dictionary: %s", e)
            _COMMON_WORD_FREQ = {}
    return _COMMON_WORD_FREQ


@lru_cache(maxsize=4096)
def _is_common_phrase(window: str) -> bool:
    freq_map = _common_word_freq()
    if freq_map.get(window, 0) >= HOTWORD_COMMON_WORD_FREQ:
        return True
    try:
        import jieba

        tokens = jieba.lcut(window)
    except Exception:
        return False
    if len(tokens) < 2 or any(len(token) < 2 for token in tokens):
        return False
    return all(freq_map.get(token, 0) >= HOTWORD_COMMON_WORD_FREQ for token in tokens)


@lru_cache(maxsize=1024)
def _common_word_spans(text: str) -> Tuple[Tuple[int, int], ...]:
    freq_map = _common_word_freq()
    spans = []
    length = len(text)
    for start in range(length):
        for size in range(2, min(8, length - start) + 1):
            if freq_map.get(text[start : start + size], 0) >= HOTWORD_COMMON_WORD_FREQ:
                spans.append((start, start + size))
    return tuple(spans)


def _syllable_score(
    a: Tuple[str, Optional[str], str],
    b: Tuple[str, Optional[str], str],
    fuzz,
) -> float:
    ai, af, at = a
    bi, bf, bt = b
    if af is None or bf is None:
        return 1.0 if af is None and bf is None and ai == bi else 0.0
    if ai == bi and af == bf:
        return 1.0 if at == bt else 0.93
    if ai == bi:
        return 0.65 + 0.25 * (fuzz.ratio(af, bf) / 100.0)
    if af == bf:
        return 0.45 + 0.2 * (fuzz.ratio(ai, bi) / 100.0)
    return 0.5 * (fuzz.ratio(ai + af, bi + bf) / 100.0)


class HotwordRetriever:
    """用等长滑窗拼音对齐从热词表中检索 Top-K 候选，并过滤常用词误命中。"""

    def __init__(self, hotwords: List[str]):
        self.hotwords: List[str] = []
        self._norm: List[str] = []
        self._py: List[Tuple[Tuple[str, Optional[str], str], ...]] = []
        self._py_key: List[str] = []
        self._seen = set()
        for hw in hotwords:
            norm = _normalize_text(hw)
            if len(norm) < 2 or norm in self._seen:
                continue
            py = tuple(_char_pinyin(ch) for ch in norm)
            self._seen.add(norm)
            self.hotwords.append(hw)
            self._norm.append(norm)
            self._py.append(py)
            self._py_key.append(
                "".join(initial + (final or "") for initial, final, _ in py)
            )

    def _is_common_word(self, window: str) -> bool:
        return window in self._seen or _is_common_phrase(window)

    def retrieve_matches(
        self,
        text: str,
        top_k: Optional[int] = None,
        min_score: Optional[float] = None,
    ) -> List[Tuple[str, str, float]]:
        from rapidfuzz import fuzz

        top_k = HOTWORD_TOP_K if top_k is None else top_k
        min_score = HOTWORD_MIN_SCORE if min_score is None else min_score
        if not self.hotwords or not text.strip() or top_k <= 0:
            return []

        text_norm = _normalize_text(text)
        if len(text_norm) < 2:
            return []
        text_py = tuple(_char_pinyin(ch) for ch in text_norm)

        protected_spans = []
        for known in self._seen:
            start = text_norm.find(known)
            while start != -1:
                protected_spans.append((start, start + len(known)))
                start = text_norm.find(known, start + 1)
        common_spans = _common_word_spans(text_norm)

        scored = []
        for hw, hw_norm, hw_py, hw_key in zip(
            self.hotwords, self._norm, self._py, self._py_key
        ):
            n = len(hw_norm)
            if n > len(text_norm) or hw_norm in text_norm:
                continue
            best_score = 0.0
            best_pos = -1
            for pos in range(len(text_norm) - n + 1):
                end = pos + n
                window = text_norm[pos:end]
                if window in self._seen:
                    continue
                if any(pos < pe and start < end for start, pe in protected_spans):
                    continue
                if any((ts < pos < te) or (ts < end < te) for ts, te in common_spans):
                    continue
                score = 0.0
                for hw_syl, text_syl in zip(hw_py, text_py[pos:end]):
                    score += _syllable_score(hw_syl, text_syl, fuzz)
                score /= n
                if score < min_score or score <= best_score:
                    continue
                if score < 0.93 and not any(
                    a == b for a, b in zip(hw_norm, window)
                ):
                    continue
                if self._is_common_word(window):
                    continue
                best_score = score
                best_pos = pos
            if best_pos >= 0:
                window = text_norm[best_pos : best_pos + n]
                scored.append((best_score, hw, hw_key, best_pos, best_pos + n, window))

        scored.sort(key=lambda item: (item[0], item[4] - item[3]), reverse=True)

        selected = []
        selected_py: List[str] = []
        used_spans: List[Tuple[int, int]] = []
        for score, hw, hw_key, start, end, window in scored:
            if any(not (end <= s or start >= e) for s, e in used_spans):
                continue
            if any(fuzz.ratio(hw_key, sp) / 100.0 >= 0.92 for sp in selected_py):
                continue
            selected.append((hw, window, score))
            selected_py.append(hw_key)
            used_spans.append((start, end))
            if len(selected) >= top_k:
                break
        return selected

    def retrieve(
        self,
        text: str,
        top_k: Optional[int] = None,
        min_score: Optional[float] = None,
    ) -> List[str]:
        return [hw for hw, _, _ in self.retrieve_matches(text, top_k, min_score)]


@lru_cache(maxsize=8)
def _get_retriever_cached(hotwords: Tuple[str, ...]) -> HotwordRetriever:
    return HotwordRetriever(list(hotwords))


def get_retriever(hotwords: List[str]) -> HotwordRetriever:
    return _get_retriever_cached(tuple(hotwords))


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

                retriever = get_retriever(hotword_list)
                matches = retriever.retrieve_matches(
                    first_text, top_k=HOTWORD_TOP_K, min_score=HOTWORD_MIN_SCORE
                )
                top_hotwords = [] if HOTWORD_DRY_RUN else [m[0] for m in matches]
                effective_context = build_context(top_hotwords, context)
                logger.info(
                    "Qwen3-ASR two-pass: first=%s matches=%s dry_run=%s top_hotwords=%s",
                    first_pass_model,
                    [(hw, win, round(score, 3)) for hw, win, score in matches],
                    HOTWORD_DRY_RUN,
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
