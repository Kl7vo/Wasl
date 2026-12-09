from __future__ import annotations
import os, tempfile
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from faster_whisper import WhisperModel

BASE = Path(__file__).resolve().parent
MAX_UPLOAD = int(os.getenv('WASL_MAX_UPLOAD_MB', '500')) * 1024 * 1024
app = FastAPI(title='Wasl Transcription API', version='1.0.0')
_models: dict[str, WhisperModel] = {}
ALLOWED_MODELS = {'small', 'medium', 'large-v3'}

@app.get('/api/health')
def health():
    return {'ok': True, 'service': 'wasl-whisper', 'models': sorted(ALLOWED_MODELS)}

def get_model(name: str) -> WhisperModel:
    if name not in ALLOWED_MODELS:
        raise HTTPException(400, 'اسم النموذج غير مدعوم.')
    if name not in _models:
        device = os.getenv('WHISPER_DEVICE', 'auto')
        compute = os.getenv('WHISPER_COMPUTE_TYPE', 'int8')
        try:
            _models[name] = WhisperModel(name, device=device, compute_type=compute)
        except Exception as exc:
            raise HTTPException(500, f'تعذر تحميل نموذج Whisper: {exc}')
    return _models[name]

@app.post('/api/transcribe')
async def transcribe(file: UploadFile = File(...), language: str = Form('ar'), model: str = Form('medium')):
    suffix = Path(file.filename or 'media.bin').suffix[:12] or '.bin'
    temp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            temp_path = tmp.name
            size = 0
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD:
                    raise HTTPException(413, f'حجم الملف يتجاوز الحد ({MAX_UPLOAD // (1024*1024)} MB).')
                tmp.write(chunk)
        if size == 0:
            raise HTTPException(400, 'الملف فارغ.')
        whisper = get_model(model)
        lang = None if language == 'auto' else language
        segments, info = whisper.transcribe(
            temp_path,
            language=lang,
            word_timestamps=True,
            vad_filter=True,
            beam_size=5,
            condition_on_previous_text=True,
        )
        words = []
        full_segments = []
        for seg in segments:
            seg_text = (seg.text or '').strip()
            full_segments.append({'start': round(float(seg.start), 3), 'end': round(float(seg.end), 3), 'text': seg_text})
            for item in (seg.words or []):
                token = (item.word or '').strip()
                if token and item.end is not None and item.start is not None:
                    words.append({'text': token, 'start': round(float(item.start), 3), 'end': round(float(item.end), 3)})
        if not words:
            raise HTTPException(422, 'لم يستطع المحرك استخراج كلمات ذات توقيت. جرّب ملفًا أوضح.')
        return {'language': info.language, 'language_probability': round(float(info.language_probability), 4), 'duration': round(float(info.duration), 3), 'text': ' '.join(x['text'] for x in words), 'words': words, 'segments': full_segments, 'model': model}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(500, f'خطأ أثناء معالجة الملف. تحقق من تثبيت FFmpeg وصيغة الملف. التفاصيل: {exc}')
    finally:
        await file.close()
        if temp_path:
            try: os.unlink(temp_path)
            except OSError: pass

@app.get('/')
def home():
    return FileResponse(BASE / 'wasm_studio.html')

