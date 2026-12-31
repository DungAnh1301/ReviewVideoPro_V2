"""Validate published subtitles against the original audio, independently of account settings."""

from functools import lru_cache
import logging
import re
import unicodedata


logger = logging.getLogger(__name__)
# French, Spanish and Portuguese share many accents with Vietnamese. These
# vowels with tone marks are specific enough to reject even a single mixed line.
_VIETNAMESE_TEXT = re.compile(
    r"[ơưẠ-ỹ]|\b(?:xin\s*ch[àa]o|cảm\s*ơn|tiếng\s*việt|chúng\s+ta|các\s+bạn|"
    r"tôi|đây|đã|đang|đó|đâu|đi|vâng)\b",
    re.IGNORECASE,
)
# MP4/MKV audio tags commonly use ISO 639-2 while Whisper returns ISO 639-1.
_AUDIO_CODES = {
    'fra': 'fr', 'fre': 'fr', 'eng': 'en', 'vie': 'vi', 'jpn': 'ja', 'kor': 'ko',
    'zho': 'zh', 'chi': 'zh', 'spa': 'es', 'deu': 'de', 'ger': 'de', 'por': 'pt',
    'ita': 'it', 'rus': 'ru', 'tha': 'th', 'ind': 'id', 'ara': 'ar', 'hin': 'hi',
    'nld': 'nl', 'dut': 'nl', 'pol': 'pl', 'tur': 'tr', 'ukr': 'uk', 'swe': 'sv',
}


def language_code(locale: str) -> str:
    code = str(locale or '').strip().replace('_', '-').split('-')[0].lower()
    return code if re.fullmatch('[a-z]{2}', code) else _AUDIO_CODES.get(code, '')


@lru_cache(maxsize=1)
def _detector_factory():
    from langdetect.detector_factory import DetectorFactory, PROFILES_DIRECTORY

    factory = DetectorFactory()
    factory.load_profile(PROFILES_DIRECTORY)
    factory.seed = 0
    return factory


@lru_cache(maxsize=128)
def detect_text_language(text: str) -> str:
    """Return a confident local language estimate, or an empty string on ambiguity."""
    if not text or sum(ch.isalpha() for ch in text) < 4:
        return ''
    try:
        from langdetect.lang_detect_exception import LangDetectException
        detector = _detector_factory().create()
        detector.append(text)
        try:
            guesses = detector.get_probabilities()
        except LangDetectException:
            return ''
    except (ImportError, OSError) as exc:
        logger.warning('Thiếu bộ nhận diện ngôn ngữ phụ đề (%s).', exc)
        return ''
    return language_code(guesses[0].lang) if guesses and guesses[0].prob >= .80 else ''


def is_vietnamese(text: str) -> bool:
    text = unicodedata.normalize('NFC', text)
    return bool(_VIETNAMESE_TEXT.search(text)) or detect_text_language(text) == 'vi'


def source_language(media: dict, speech_cues=None) -> str:
    """Only selected audio metadata or speech from the source may establish its language."""
    language = language_code(media.get('_audio_language') or media.get('source_language'))
    if language or not speech_cues:
        return language
    detected = language_code(speech_cues[0].get('detected_language'))
    if detected:
        return detected
    sample = ' '.join(str(c.get('text') or '') for c in speech_cues[:100])
    return detect_text_language(sample)


def _display_text(cue: dict, field: str) -> str:
    words = cue.get(field)
    if isinstance(words, dict):
        tokens = words.get('text') or []
    elif isinstance(words, list):
        tokens = [w.get('word') or w.get('text') for w in words if isinstance(w, dict)]
    else:
        tokens = []
    return ' '.join(str(t).strip() for t in tokens if t and str(t).strip()) or str(cue.get('text') or '')


def allow_subtitles(cues, language: str, *, log=None) -> bool:
    """Check both sentence and karaoke text. An unsafe track must also lose its SRT fallback."""
    emit = log or logger.info
    expected = language_code(language)
    if not expected or expected == 'vi' or not cues:
        reason = 'chưa xác định được tiếng gốc' if not expected else 'thiếu phụ đề gốc'
        if expected == 'vi':
            reason = 'đã chặn tiếng Việt'
        emit(f'⏭ [Phụ đề] Bỏ qua vì {reason}.')
        return False

    for cue in cues:
        if cue.get('detected_language'):
            detected = language_code(cue['detected_language'])
            if detected and detected != expected:
                emit(f'⏭ [Phụ đề] Tiếng gốc {expected}, Whisper nhận diện {detected}. Bỏ phụ đề.')
                return False

    sentences = ' '.join(str(c.get('text') or '') for c in cues).strip()
    tracks = [sentences]
    for field in ('words', 'frag_words'):
        if any(c.get(field) for c in cues):
            displayed = ' '.join(_display_text(c, field) for c in cues).strip()
            # Sparse word metadata can contain just the highlighted word of a sentence.
            if displayed not in sentences and displayed not in tracks:
                tracks.append(displayed)
    for text in tracks:
        if is_vietnamese(text):
            emit('⏭ [Phụ đề] Phát hiện tiếng Việt, bỏ phụ đề.')
            return False
        actual = detect_text_language(text)
        if actual != expected:
            emit(f'⏭ [Phụ đề] Tiếng gốc {expected}, phụ đề {actual or "chưa xác định"}. Bỏ phụ đề.')
            return False
        # Check the whole track, including late parts beyond the detector's sample limit.
        for start in range(0, len(text), 400):
            end = min(start + 400, len(text))
            # Include context for a short final fragment to avoid guessing from a single name.
            section = detect_text_language(text[max(0, min(start, end - 120)):end])
            if section and section != expected:
                emit(f'⏭ [Phụ đề] Có đoạn tiếng {section} khác tiếng gốc {expected}. Bỏ phụ đề.')
                return False
    return True
