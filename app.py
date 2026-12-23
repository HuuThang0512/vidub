"""ViDub - local video subtitle + voice-over tool.
Run: python app.py  ->  http://localhost:7860
"""
import os, json, uuid, threading, subprocess, time, re, asyncio, wave, array, traceback, shutil
from flask import Flask, request, jsonify, send_file, send_from_directory, abort

ROOT = os.path.dirname(os.path.abspath(__file__))
PORTABLE = os.path.isdir(os.path.join(ROOT, '.venv'))  # installed by Cai_dat.bat
_ff = os.path.join(ROOT, 'tools', 'ffmpeg', 'bin')
if os.path.isdir(_ff): os.environ['PATH'] = _ff + os.pathsep + os.environ.get('PATH', '')
if PORTABLE: os.environ.setdefault('HF_HOME', os.path.join(ROOT, 'models'))  # keep models inside the app folder
os.environ.setdefault('HF_HUB_DISABLE_SYMLINKS_WARNING', '1')
import sys
if os.name == 'nt':
    _Popen = subprocess.Popen
    class _NoWinPopen(_Popen):
        def __init__(self, *a, **kw):
            if not kw.get('creationflags'): kw['creationflags'] = 0x08000000  # CREATE_NO_WINDOW
            super().__init__(*a, **kw)
    subprocess.Popen = _NoWinPopen
VERSION = (open(os.path.join(ROOT, 'VERSION'), encoding='utf-8').read().strip()
           if os.path.exists(os.path.join(ROOT, 'VERSION')) else 'dev')
JOBS = os.path.join(ROOT, 'jobs')
os.makedirs(JOBS, exist_ok=True)
CFG = os.path.join(ROOT, 'config.json')
app = Flask(__name__, static_folder=os.path.join(ROOT, 'static'))
STATE = {}  # job_id -> runtime status
LOCK = threading.Lock()

# ---------------- helpers ----------------
def jdir(j):
    if not re.fullmatch(r'[a-f0-9]{12}', j or ''): abort(404)
    p = os.path.join(JOBS, j)
    if not os.path.isdir(p): abort(404)
    return p

def load_cfg():
    try: return json.load(open(CFG, encoding='utf-8'))
    except Exception: return {}

def save_cfg(d):
    c = load_cfg(); c.update(d); json.dump(c, open(CFG, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

def meta(j, **kw):
    p = os.path.join(jdir(j), 'meta.json')
    m = json.load(open(p, encoding='utf-8')) if os.path.exists(p) else {}
    if kw:
        m.update(kw); json.dump(m, open(p, 'w', encoding='utf-8'), ensure_ascii=False)
    return m

def segs_path(j): return os.path.join(jdir(j), 'segs.json')
def get_segs(j):
    p = segs_path(j)
    return json.load(open(p, encoding='utf-8')) if os.path.exists(p) else []
def put_segs(j, s): json.dump(s, open(segs_path(j), 'w', encoding='utf-8'), ensure_ascii=False, indent=0)

def status(j, step=None, progress=None, msg=None, error=None, busy=None):
    with LOCK:
        s = STATE.setdefault(j, {'step': 'idle', 'progress': 0, 'msg': '', 'error': None, 'busy': False})
        if step is not None: s['step'] = step
        if progress is not None: s['progress'] = progress
        if msg is not None: s['msg'] = msg
        if error is not None or step is not None: s['error'] = error
        if busy is not None: s['busy'] = busy
        return dict(s)

class Cancelled(Exception): pass

def check(j):
    if STATE.get(j, {}).get('cancel'): raise Cancelled()

def run_bg(j, fn, *a):
    if STATE.get(j, {}).get('busy'): return False
    status(j, busy=True, error=None)
    STATE[j]['cancel'] = False
    def wrap():
        try: fn(j, *a)
        except Cancelled:
            STATE[j]['cancel'] = False
            status(j, step='cancelled', progress=0, msg='Đã hủy. Anh chỉnh lại rồi bấm chạy lại khi muốn.', busy=False)
        except Exception as e:
            traceback.print_exc(); status(j, step='error', error=str(e), busy=False)
        else: status(j, busy=False)
    threading.Thread(target=wrap, daemon=True).start(); return True

def probe(path):
    out = subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries', 'format=duration:stream=width,height,codec_type',
                                   '-of', 'json', path])
    d = json.loads(out); w = h = None
    for s in d.get('streams', []):
        if s.get('codec_type') == 'video' and s.get('width'): w, h = s['width'], s['height']; break
    return float(d['format']['duration']), w, h

def dur(p):
    return float(subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', p]).strip())

# ---------------- 1. transcribe ----------------
WHISPER = {}
def do_transcribe(j, model_size, lang):
    d = jdir(j)
    status(j, step='transcribe', progress=0, msg='Đang tách âm thanh...')
    wav = os.path.join(d, 'audio16k.wav')
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', os.path.join(d, 'input.mp4'), '-ac', '1', '-ar', '16000', wav], check=True)
    total = dur(wav)
    status(j, msg=f'Đang chuẩn bị model Whisper "{model_size}"...')
    from faster_whisper import WhisperModel
    key = model_size
    model_size = local_whisper(j, model_size)
    if key not in WHISPER:
        try:
            if not gpu_ok(model_size): raise RuntimeError('no usable GPU')
            mm = WhisperModel(model_size, device='cuda', compute_type='float16')
            import numpy as np
            list(mm.transcribe(np.zeros(32000, dtype=np.float32), language='en')[0])  # generator is lazy: force a real GPU run
            WHISPER[key] = mm
        except Exception:
            try: WHISPER[key] = WhisperModel(model_size, device='cpu', compute_type='int8')
            except Exception:
                if os.path.isdir(model_size) and model_size.startswith(os.path.join(ROOT, 'models')):
                    shutil.rmtree(model_size, ignore_errors=True)  # corrupt download -> fetch again
                    model_size = local_whisper(j, key)
                    WHISPER[key] = WhisperModel(model_size, device='cpu', compute_type='int8')
                else: raise
    m = WHISPER[key]
    # decode the 16k mono wav ourselves (avoids PyAV version incompatibilities in faster-whisper)
    import numpy as np
    with wave.open(wav) as wf:
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    segs_iter, info = m.transcribe(pcm, language=(lang or None), vad_filter=True, word_timestamps=True,
                                   condition_on_previous_text=False, vad_parameters={'min_silence_duration_ms': 500})
    words = []; prev_txt = None; dropped = 0
    for s in segs_iter:
        check(j)
        status(j, progress=min(99, int(s.end / total * 100)), msg=f'Đang nghe lời thoại... {int(s.end)}s / {int(total)}s')
        txt = (s.text or '').strip()
        # skip hallucinations: music/noise read as speech, repetition loops, duplicated lines
        if (s.no_speech_prob > 0.5 and s.avg_logprob < -0.7) or s.avg_logprob < -1.2 \
                or s.compression_ratio > 2.4 or not txt or txt == prev_txt:
            dropped += 1; continue
        prev_txt = txt
        for w in (s.words or []):
            if w.end - w.start > 3 and len(w.word.strip()) <= 2: continue  # one char stretched over seconds = bogus
            words.append([w.start, w.end, w.word])
    # group words into sentence-ish cues
    cues, cur = [], None
    for ws, we, t in words:
        if cur and (ws - cur[1] > 1.2): cues.append(cur); cur = None
        if cur is None: cur = [ws, we, t.strip()]
        else: cur[1] = we; cur[2] += t
        txt = cur[2].strip()
        if (re.search(r'[.?!。？！]["”」]?$', txt) and (cur[1] - cur[0] > 2.5 or len(txt) > 50)) or cur[1] - cur[0] > 8 or (re.search(r'[,;:，、；：]$', txt) and cur[1] - cur[0] > 5):
            cues.append(cur); cur = None
    if cur: cues.append(cur)
    out = [{'start': round(a, 2), 'end': round(b, 2), 'src': t.strip(), 'tgt': ''} for a, b, t in cues if t.strip()]
    put_segs(j, out); meta(j, src_lang=info.language)
    status(j, step='transcribed', progress=100, msg=f'Xong: {len(out)} câu (ngôn ngữ: {info.language})' + (f' · bỏ {dropped} đoạn nhiễu' if dropped else ''))

WFILES = ('config.json', 'tokenizer.json', 'vocabulary.txt', 'model.bin')
MIRRORS = ('https://huggingface.co', 'https://hf-mirror.com')

_GPU = {}
def gpu_ok(path):
    """Test the CUDA Whisper path in a separate process with a timeout: a missing cuBLAS/cuDNN DLL can
    hang or crash the app's own thread forever (stuck at 'loading Whisper')."""
    if 'ok' not in _GPU:
        code = ("import sys,numpy as np;from faster_whisper import WhisperModel;"
                "m=WhisperModel(sys.argv[1],device='cuda',compute_type='float16');"
                "list(m.transcribe(np.zeros(32000,dtype=np.float32),language='en')[0]);print('GPUOK')")
        try:
            r = subprocess.run([sys.executable.replace('pythonw.exe', 'python.exe'), '-c', code, path],
                               capture_output=True, text=True, timeout=90, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            _GPU['ok'] = 'GPUOK' in r.stdout
        except Exception: _GPU['ok'] = False
        print('Whisper GPU usable:', _GPU['ok'])
    return _GPU['ok']

def local_whisper(j, name):
    """Return a local folder with the Whisper model, downloading it (resumable, fastest mirror, with progress) if needed."""
    import urllib.request
    d = os.path.join(ROOT, 'models', f'faster-whisper-{name}')
    try:
        from huggingface_hub import snapshot_download
        hub = snapshot_download(f'Systran/faster-whisper-{name}', local_files_only=True)
        if all(os.path.exists(os.path.join(hub, f)) for f in WFILES): return hub
    except Exception: pass
    if all(os.path.exists(os.path.join(d, f)) for f in WFILES) and not os.path.exists(os.path.join(d, 'model.bin.part')):
        return d
    os.makedirs(d, exist_ok=True)
    def speed(base):  # bytes received in 4 s
        try:
            req = urllib.request.Request(f'{base}/Systran/faster-whisper-{name}/resolve/main/model.bin', headers={'User-Agent': 'ViDub'})
            with urllib.request.urlopen(req, timeout=8) as r:
                t0 = time.time(); n = 0
                while time.time() - t0 < 4:
                    c = r.read(65536)
                    if not c: break
                    n += len(c)
                return n
        except Exception: return 0
    status(j, msg='Đang chọn máy chủ tải model nhanh nhất...')
    base = max(MIRRORS, key=speed)
    for f in WFILES:
        out = os.path.join(d, f)
        if os.path.exists(out): continue
        part = out + '.part'
        for attempt in range(6):
            check(j)
            try:
                have = os.path.getsize(part) if os.path.exists(part) else 0
                req = urllib.request.Request(f'{base}/Systran/faster-whisper-{name}/resolve/main/{f}',
                                             headers={'User-Agent': 'ViDub', **({'Range': f'bytes={have}-'} if have else {})})
                with urllib.request.urlopen(req, timeout=30) as r:
                    total = have + int(r.headers.get('Content-Length') or 0)
                    if have and r.status != 206: have = 0; open(part, 'wb').close()
                    with open(part, 'ab') as fo:
                        t0 = time.time(); got = 0
                        while True:
                            check(j)
                            c = r.read(1 << 20)
                            if not c: break
                            fo.write(c); got += len(c)
                            if f == 'model.bin' and total:
                                sp = got / max(0.1, time.time() - t0) / 1e6
                                status(j, progress=int((have + got) / total * 100),
                                       msg=f'Đang tải model Whisper "{name}" (chỉ lần đầu): {(have + got) / 1e6:,.0f}/{total / 1e6:,.0f} MB · {sp:.1f} MB/s')
                if total and os.path.getsize(part) != total:
                    raise RuntimeError(f'file thiếu ({os.path.getsize(part)}/{total} byte)')
                os.replace(part, out); break
            except Cancelled: raise
            except Exception as e:
                if attempt == 5: raise RuntimeError(f'Không tải được model Whisper: {e}')
                time.sleep(3)
    return d

# ---------------- 2. translate ----------------
def gclient(key, timeout_ms=180000):
    """Gemini client pinned to v1beta (newer google-genai defaults to v1, where JSON mode is not available)."""
    from google import genai
    from google.genai import types
    try: return genai.Client(api_key=key, http_options=types.HttpOptions(api_version='v1beta', timeout=timeout_ms))
    except Exception: return genai.Client(api_key=key)

def parse_json_array(txt):
    txt = (txt or '').strip()
    if txt.startswith('```'): txt = txt.strip('`').split('\n', 1)[-1].rsplit('```', 1)[0]
    a, b = txt.find('['), txt.rfind(']')
    return json.loads(txt[a:b + 1] if a >= 0 and b > a else txt)

def gemini_models(key):
    from google import genai
    c = gclient(key)
    names = []
    for m in c.models.list():
        acts = getattr(m, 'supported_actions', None) or []
        n = m.name.replace('models/', '')
        if 'generateContent' in acts and 'gemini' in n and not any(x in n for x in ('embedding', 'tts', 'image', 'audio', 'live')):
            names.append(n)
    return names

KEY_MODELS = {}
FALLBACK_MODELS = ['gemini-3.5-flash', 'gemini-2.5-flash', 'gemini-flash-latest', 'gemini-3.5-flash-lite', 'gemini-2.5-flash-lite']
BUSY = ('429', 'RESOURCE_EXHAUSTED', '503', '504', 'UNAVAILABLE', 'DEADLINE_EXCEEDED', 'overloaded', 'high demand', 'timed out', 'Timeout')

def gem_call(key, model, prompt, want_json=True, temperature=0.3):
    """Gemini call; if the chosen model is overloaded / times out, automatically try backup models."""
    model = model or FALLBACK_MODELS[0]
    chain = [model] + [m for m in FALLBACK_MODELS if m != model]
    try:  # also every other text model this key can use (each has its own free quota)
        if key not in KEY_MODELS: KEY_MODELS[key] = gemini_models(key)
        ok = [m for m in KEY_MODELS[key] if not any(x in m for x in ('banana', 'robotics', 'computer-use', 'transcribe', 'customtools'))]
        extra = [m for m in ok if m not in chain and 'pro' not in m and 'preview' not in m]
        extra += [m for m in ok if m not in chain and m not in extra]
        chain += extra
    except Exception: pass
    last = None
    for m in chain:
        try:
            return _gem_call1(key, m, prompt, want_json, temperature)
        except Exception as e:
            last = e
            if not any(x in str(e) for x in BUSY) and 'NOT_FOUND' not in str(e) and '404' not in str(e): raise
            print('Gemini', m, 'busy/unavailable -> trying next model:', str(e)[:80])
    if '429' in str(last) or 'RESOURCE_EXHAUSTED' in str(last):
        raise RuntimeError('Key Gemini miễn phí đã hết lượt gọi hôm nay (mọi model). Đợi sang ngày mai, thêm key Gemini khác, hoặc bật thanh toán cho key.')
    raise last

def _gem_call1(key, model, prompt, want_json, temperature):
    from google.genai import types
    c = gclient(key, 90000)
    last = None
    for attempt in range(3):
        try:
            try:
                cfg = types.GenerateContentConfig(temperature=temperature, **({'response_mime_type': 'application/json'} if want_json else {}))
                r = c.models.generate_content(model=model, contents=prompt, config=cfg)
            except Exception as je:
                if not want_json or ('JSON mode' not in str(je) and 'response_mime_type' not in str(je)): raise
                r = c.models.generate_content(model=model, contents=prompt, config=types.GenerateContentConfig(temperature=temperature))
            if not want_json: return (r.text or '').strip()
            txt = (r.text or '').strip()
            if txt.startswith('```'): txt = txt.strip('`').split('\n', 1)[-1].rsplit('```', 1)[0]
            return json.loads(txt)
        except Exception as e:
            last = e
            if any(x in str(e) for x in ('API_KEY_INVALID', 'PERMISSION_DENIED', 'API key not valid', 'NOT_FOUND')): raise
            if any(x in str(e) for x in ('503', 'UNAVAILABLE', 'high demand', 'overloaded')): raise  # overloaded -> switch model now
            if any(x in str(e) for x in ('504', 'DEADLINE_EXCEEDED', 'timed out')) and attempt >= 1: raise  # slow model -> switch fast
            if attempt < 2: time.sleep(3 * (attempt + 1))
    raise last

PRONOUNS = {
    'auto': 'Choose natural Vietnamese pronouns from the relationship between speaker and audience; keep them CONSISTENT for the whole video.',
    'ban-minh': 'Speaker refers to self as "mình", addresses the audience as "bạn" / "các bạn".',
    'toi-ban': 'Speaker refers to self as "tôi", addresses the audience as "bạn" / "các bạn".',
    'anh-em': 'Speaker refers to self as "anh", addresses the listener as "em" (warm, older-to-younger).',
    'em-anh': 'Speaker refers to self as "em", addresses the listener as "anh" / "chị".',
    'tao-may': 'Very casual, friends/arguments: "tao" / "mày".',
}
STYLES = {
    'natural': 'natural, conversational spoken Vietnamese, like a good Vietnamese YouTuber',
    'formal': 'clear, polite, slightly formal Vietnamese suitable for lectures/news',
    'story': 'vivid storytelling Vietnamese (kể chuyện), smooth and emotional',
    'genz': 'playful, witty GenZ Vietnamese, but still easy to understand',
}

def analyze_transcript(key, model, segs, target, context):
    lines = '\n'.join(f"{i}: {s['src']}" for i, s in enumerate(segs))
    if len(lines) > 60000: lines = lines[:60000] + '\n...'
    prompt = f"""You are preparing to translate a video's subtitles into {target}.
Below is the FULL transcript, auto-generated by speech recognition (it may contain recognition mistakes, and lines are fragments of continuous speech).
{('User notes: ' + context) if context else ''}

Return JSON with these keys:
- "summary": 2-4 sentences in Vietnamese: what the video is about.
- "genre": short Vietnamese label (e.g. "bài giảng công nghệ", "phim ngắn tình cảm", "review sản phẩm").
- "speakers": Vietnamese description of who speaks to whom (narrator? characters? their relationship, gender, age if inferable).
- "pronouns": the Vietnamese pronoun pair you recommend (e.g. "mình - các bạn").
- "tone": Vietnamese description of tone/style.
- "glossary": list of {{"src": term, "tgt": translation or "giữ nguyên"}} for names, technical terms, recurring phrases (max 30). Fix obvious recognition errors of names here.

TRANSCRIPT:
{lines}"""
    r = gem_call(key, model, prompt, want_json=True, temperature=0.2)
    return r if isinstance(r, dict) else {}

def notes_text(an):
    if not an: return ''
    g = '; '.join(f"{x.get('src')} → {x.get('tgt')}" for x in (an.get('glossary') or []) if x.get('src'))
    return '\n'.join(x for x in [
        f"Nội dung: {an.get('summary', '')}", f"Thể loại: {an.get('genre', '')}", f"Người nói: {an.get('speakers', '')}",
        f"Xưng hô: {an.get('pronouns', '')}", f"Giọng điệu: {an.get('tone', '')}", f"Thuật ngữ: {g}" if g else ''] if x.strip())

def tr_gemini(key, model, texts, target, context, notes='', before=None, after=None, pronoun='auto', style='natural', glossary=''):
    before = before or []; after = after or []
    prev = '\n'.join(f'- "{s}" => "{t}"' for s, t in before) or '(start of video)'
    nxt = '\n'.join(f'- "{s}"' for s in after) or '(end of video)'
    items = '\n'.join(f'{i}: {s}' for i, s in enumerate(texts))
    prompt = f"""You are a professional subtitle translator and dubbing script writer. Translate into {target}.

ABOUT THIS VIDEO (read carefully, use it to get meaning, tone and pronouns right):
{notes or '(no notes)'}
{('Extra instructions from the user: ' + context) if context else ''}
{('User glossary (MUST follow): ' + glossary) if glossary else ''}

RULES:
1. Lines are consecutive FRAGMENTS of continuous speech, auto-transcribed (may contain recognition errors). Understand the full sentence across neighbouring lines, translate the MEANING (not word by word), then split your translation so each output line matches the content of its source line. Never move content to another line, never merge or drop lines.
2. If a source word is obviously a speech-recognition mistake, translate what the speaker clearly meant.
3. Pronouns: {PRONOUNS.get(pronoun, PRONOUNS['auto'])}
4. Style: {STYLES.get(style, STYLES['natural'])}. Sound like a native Vietnamese speaker, avoid literal "translationese" (e.g. avoid overusing "được", "bởi", "một cách", "điều đó").
5. This will be read aloud as a voice-over in the same time slot: keep each line about as long as the source (spoken length), short and punchy.
6. Keep brand/product names; keep well-known technical terms (API, prompt, token...) in English unless the glossary says otherwise.

PREVIOUS LINES (already translated, for continuity only):
{prev}

LINES TO TRANSLATE (id: text):
{items}

NEXT LINES (context only, do NOT translate):
{nxt}

Return ONLY a JSON array of exactly {len(texts)} strings, in the same order as the ids."""
    for attempt in range(3):
        arr = gem_call(key, model, prompt, want_json=True)
        if isinstance(arr, dict):
            arr = next((v for v in arr.values() if isinstance(v, list)), arr)
        if isinstance(arr, list) and len(arr) == len(texts): return [str(x).strip() for x in arr]
        prompt += f"\n\nIMPORTANT: your previous answer had {len(arr) if isinstance(arr, list) else '?'} items. Return EXACTLY {len(texts)} strings."
    raise ValueError(f'Gemini trả về sai số dòng ({len(arr) if isinstance(arr, list) else "?"} thay vì {len(texts)})')

def tr_cloud(key, texts, target_code):
    import requests
    r = requests.post('https://translation.googleapis.com/language/translate/v2', params={'key': key},
                      json={'q': texts, 'target': target_code, 'format': 'text'}, timeout=60)
    if r.status_code != 200: raise RuntimeError('Cloud Translation lỗi: ' + r.text[:300])
    import html
    return [html.unescape(t['translatedText']) for t in r.json()['data']['translations']]

def explain_key_error(svc, e):
    s = str(e)
    hint = ''
    if 'API keys are not supported' in s or ('401' in s and svc.startswith('Cloud')):
        hint = 'Key AI Studio (bắt đầu bằng AQ.) chỉ dùng được cho Gemini. Ở ô "Dịch bằng" hãy chọn Gemini'
    elif 'API_KEY_INVALID' in s or 'API key not valid' in s: hint = 'Key sai hoặc đã bị xóa. Tạo key mới tại aistudio.google.com/app/apikey'
    elif 'PERMISSION_DENIED' in s or '403' in s: hint = 'Key chưa được phép dùng dịch vụ này. Hãy tạo key tại aistudio.google.com/app/apikey (không phải Cloud Console)'
    elif 'RESOURCE_EXHAUSTED' in s or '429' in s: hint = 'Hết hạn mức miễn phí tạm thời, chờ 1 phút rồi thử lại hoặc chọn model flash-lite'
    elif 'FAILED_PRECONDITION' in s or 'location' in s.lower(): hint = 'Gemini miễn phí không hỗ trợ khu vực/tài khoản này, cần bật billing'
    elif 'NOT_FOUND' in s or '404' in s: hint = 'Model không tồn tại, bấm ↻ để chọn model khác'
    return f'{svc} lỗi: {hint or s[:200]}' + (f'  (chi tiết: {s[:120]})' if hint else '')

LANGS = {'vi': 'Vietnamese', 'en': 'English', 'ja': 'Japanese', 'ko': 'Korean', 'zh-CN': 'Simplified Chinese', 'fr': 'French', 'th': 'Thai'}

def fix_breaks(segs):
    """If a line ends mid-sentence, move its dangling tail (after the last . ! ? or , ;) to the start of the next line."""
    END = re.compile(r'[.!?…。！？]["”’)\]]*$')
    n = 0
    for i in range(len(segs) - 1):
        a = (segs[i].get('tgt') or '').strip(); b = (segs[i + 1].get('tgt') or '').strip()
        if not a or not b or END.search(a): continue
        cut = -1
        for m in re.finditer(r'[.!?…。！？]["”’)\]]*\s+', a): cut = m.end()
        if cut < 0 and not segs[i].get('fx'):  # comma rule only once per line -> repeated presses don't cascade
            for m in re.finditer(r'[,;:，；：]\s+', a): cut = m.end()
        if cut <= 0: continue
        tail = a[cut:].strip()
        if not tail or len(tail) > len(a) * 0.6: continue
        # move the time boundary too: line i loses the tail's share of its duration, line i+1 starts earlier
        s0 = segs[i]['start']; s1 = segs[i + 1]['start']
        nb = s0 + (s1 - s0) * (cut / max(1, len(a)))
        segs[i]['end'] = round(min(segs[i].get('end', nb), nb), 2); segs[i + 1]['start'] = round(nb, 2)
        segs[i]['fx'] = segs[i + 1]['fx'] = True  # tgt no longer maps 1:1 to src
        segs[i]['tgt'] = a[:cut].strip()
        segs[i + 1]['tgt'] = tail + ' ' + (b[0].lower() + b[1:] if b[:1].isupper() and not b[:2].isupper() else b)
        n += 1
    return n

def do_translate(j, key, provider, model, target, context, only_empty, opts=None):
    opts = opts or {}
    segs = get_segs(j)
    idx = [i for i, s in enumerate(segs) if not (only_empty and s.get('tgt'))]
    status(j, step='translate', progress=0, msg='Đang dịch...')
    if key.startswith('AQ.') and provider in ('auto', 'cloud'):
        provider = 'gemini'  # new-style AI Studio keys are Gemini-only (Cloud Translation rejects them with 401)
    model = model or 'gemini-3.5-flash'
    tname = LANGS.get(target, target)
    used = provider
    gem_err = None
    notes = (opts.get('notes') or '').strip()
    if provider in ('auto', 'gemini') and not notes:
        status(j, progress=2, msg='Bước 1/2: AI đang đọc toàn bộ lời thoại để hiểu ngữ cảnh...')
        try:
            an = analyze_transcript(key, model, segs, tname, context)
            notes = notes_text(an); meta(j, analysis=an, notes=notes)
        except Exception as e:
            if provider == 'gemini': raise RuntimeError(explain_key_error('Gemini', e))
            gem_err = e
    elif notes:
        meta(j, notes=notes)
    B = 25
    for b in range(0, len(idx), B):
        check(j)
        part = idx[b:b + B]; texts = [segs[i]['src'] for i in part]
        first, last = part[0], part[-1]
        before = [(segs[k]['src'], segs[k].get('tgt', '')) for k in range(max(0, first - 6), first) if segs[k].get('tgt')]
        after = [segs[k]['src'] for k in range(last + 1, min(len(segs), last + 5))]
        res = None
        if provider in ('auto', 'gemini') and gem_err is None:
            try:
                res = tr_gemini(key, model, texts, tname, context, notes, before, after,
                                opts.get('pronoun', 'auto'), opts.get('style', 'natural'), opts.get('glossary', ''))
                used = 'gemini'
            except Exception as e:
                if provider == 'gemini': raise RuntimeError(explain_key_error('Gemini', e))
                gem_err = e
                status(j, msg=f'Gemini không dùng được ({str(e)[:80]}), chuyển sang Cloud Translation...')
        if res is None:
            try: res = tr_cloud(key, texts, target); used = 'cloud'
            except Exception as e:
                if gem_err is None: raise RuntimeError(explain_key_error('Cloud Translation', e))
                raise RuntimeError(explain_key_error('Gemini', gem_err) + '  |  Cloud Translation: ' + str(e)[:120])
        for i, tt in zip(part, res): segs[i]['tgt'] = tt
        put_segs(j, segs)
        status(j, progress=5 + int((b + len(part)) / max(1, len(idx)) * 95),
               msg=f'Bước 2/2: đã dịch {b + len(part)}/{len(idx)} câu ({used})')
    nfix = fix_breaks(segs); put_segs(j, segs)
    status(j, step='translated', progress=100, msg=(f'Đã nối lại {nfix} câu bị cắt giữa chừng. ' if nfix else '') + f'Dịch xong bằng {"Gemini (có đọc ngữ cảnh)" if used == "gemini" else "Cloud Translation"}')

def translate_one(j, key, model, target, i, hint, opts):
    segs = get_segs(j); m = meta(j)
    notes = (opts.get('notes') or m.get('notes') or '')
    before = [(segs[k]['src'], segs[k].get('tgt', '')) for k in range(max(0, i - 6), i)]
    after = [segs[k]['src'] for k in range(i + 1, min(len(segs), i + 5))]
    ctx = ' '.join(x for x in [opts.get('context', ''), (f'For this line: {hint}' if hint else
                   'Give a better, more natural alternative than the current translation: ' + (segs[i].get('tgt') or ''))] if x)
    srcline = segs[i]['src']
    if segs[i].get('fx') and segs[i].get('tgt'):
        srcline = segs[i]['tgt']
        ctx = (ctx + ' ' if ctx else '') + 'The line is already in the target language: rewrite it more naturally, keep exactly the same meaning and content, do not add words from neighbouring lines.'
    r = tr_gemini(key, model or 'gemini-3.5-flash', [srcline], LANGS.get(target, target), ctx, notes, before, after,
                  opts.get('pronoun', 'auto'), opts.get('style', 'natural'), opts.get('glossary', ''))[0]
    segs[i]['tgt'] = r; put_segs(j, segs)
    return r

# ---------------- 3. subtitles (ASS) ----------------
def ass_color(hexc, opacity=1.0):
    hexc = (hexc or '#FFFFFF').lstrip('#')
    r, g, b = hexc[0:2], hexc[2:4], hexc[4:6]
    a = int(round((1 - float(opacity)) * 255))
    return f'&H{a:02X}{b}{g}{r}'.upper()

def ass_time(x):
    cs = int(round(x * 100)); return f'{cs // 360000}:{cs // 6000 % 60:02}:{cs // 100 % 60:02}.{cs % 100:02}'

def build_ass(path, items, st, w, h):
    # items: list of (start, end, text)
    ref = min(w, h)  # short side: same look for 16:9, sane size for 9:16
    size = int(float(st.get('size', 5)) / 100 * ref)
    align = {'bottom': 2, 'middle': 5, 'top': 8}.get(st.get('position', 'bottom'), 2)
    marginv = int(float(st.get('margin', 6)) / 100 * h)
    box = st.get('mode', 'outline') == 'box'
    primary = ass_color(st.get('color', '#FFFFFF'))
    if box:
        outline_col = ass_color(st.get('bg', '#000000'), st.get('bgOpacity', 0.6))
        border, outline, shadow, back = 3, max(1, int(size * 0.25)), 0, outline_col
    else:
        outline_col = ass_color(st.get('outlineColor', '#000000'))
        border, outline, shadow = 1, float(st.get('outlineWidth', 2)) * ref / 720, float(st.get('shadow', 1)) * ref / 720
        back = ass_color(st.get('shadowColor', '#000000'), 0.6)
    font = st.get('font', 'Arial'); bold = -1 if st.get('bold') else 0; italic = -1 if st.get('italic') else 0
    hdr = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {w}
PlayResY: {h}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font},{size},{primary},{primary},{outline_col},{back},{bold},{italic},0,0,100,100,0,0,{border},{outline:.1f},{shadow:.1f},{align},{int(w*0.06)},{int(w*0.06)},{marginv},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = []
    mode = st.get('subMode', 'line')
    if mode in ('reveal', 'karaoke', 'chunk'):
        c6 = lambda c: '&H' + c[-6:] + '&'   # \\1c wants &HBBGGRR& (no alpha)
        hl = c6(ass_color(st.get('hlColor', '#FFD400')))
        base = c6(primary)
        lines = word_events(items, st, mode, hl, base)
        open(path, 'w', encoding='utf-8-sig').write(hdr + '\n'.join(lines) + '\n')
        return
    for it in items:
        a, b, t = it[0], it[1], it[2]
        t = (t or '').replace('\n', ' ').replace('{', '(').replace('}', ')')
        if st.get('upper'): t = t.upper()
        mc = int(st.get('maxChars', 42))
        if mc > 0 and len(t) > mc:
            ws, rows, cur = t.split(' '), [], ''
            for w_ in ws:
                if cur and len(cur) + 1 + len(w_) > mc: rows.append(cur); cur = w_
                else: cur = (cur + ' ' + w_).strip()
            if cur: rows.append(cur)
            if len(rows) == 2 and len(rows[1]) < len(rows[0]) * 0.4:  # balance 2 lines
                half = len(t) // 2; k = t.rfind(' ', 0, half + 8)
                if k > 0: rows = [t[:k], t[k + 1:]]
            t = r'\N'.join(rows)
        lines.append(f'Dialogue: 0,{ass_time(a)},{ass_time(b)},Default,,0,0,0,,{t}')
    open(path, 'w', encoding='utf-8-sig').write(hdr + '\n'.join(lines) + '\n')

def wrap_words(words, mc):
    rows, cur = [], []
    for w in words:
        if cur and mc > 0 and len(' '.join(cur)) + 1 + len(w) > mc: rows.append(cur); cur = [w]
        else: cur.append(w)
    if cur: rows.append(cur)
    return rows

def word_times(words, sa, sb):
    """Estimate when each word is spoken inside [sa, sb] (weighted by length, small pause after punctuation)."""
    wts = [len(w) + 2 + (3 if re.search(r'[,.;:!?…，。！？]$', w) else 0) for w in words]
    tot = sum(wts) or 1; out = []; x = sa
    for w in wts:
        y = x + (sb - sa) * w / tot; out.append((x, y)); x = y
    return out

def word_events(items, st, mode, hl, base):
    """Build ASS Dialogue lines for word-synced modes. Times inside \\t() are ms relative to the line start."""
    ev = []
    mc = int(st.get('maxChars', 42))
    for it in items:
        a, b, t = it[0], it[1], it[2]
        sa, sb = (it[3], it[4]) if len(it) >= 5 else (a, b)
        t = ' '.join((t or '').replace('{', '(').replace('}', ')').split())
        if st.get('upper'): t = t.upper()
        words = t.split(' ')
        if not words or not t: continue
        tm = word_times(words, max(a, sa), min(b, max(sb, sa + 0.3)))
        if mode == 'chunk':
            n = max(1, int(st.get('chunkWords', 3)))
            groups = [list(range(i, min(i + n, len(words)))) for i in range(0, len(words), n)]
            for gi, g in enumerate(groups):
                ga = a if gi == 0 else tm[g[0]][0]
                gb = b if gi == len(groups) - 1 else tm[groups[gi + 1][0]][0]
                parts = []
                for k in g:
                    s0 = int((tm[k][0] - ga) * 1000); s1 = int((tm[k][1] - ga) * 1000)
                    parts.append(f'{{\\1c{base}\\t({max(0, s0)},{max(0, s0) + 1},\\1c{hl})\\t({max(1, s1)},{max(1, s1) + 1},\\1c{base})}}{words[k]}')
                ev.append(f'Dialogue: 0,{ass_time(ga)},{ass_time(max(gb, ga + 0.2))},Default,,0,0,0,,' + ' '.join(parts))
            continue
        rows = wrap_words(words, mc)
        k = 0; out_rows = []
        for r in rows:
            parts = []
            for w in r:
                s0 = max(0, int((tm[k][0] - a) * 1000))
                if mode == 'reveal':
                    parts.append(f'{{\\alpha&HFF&\\t({s0},{s0 + 120},\\alpha&H00&)}}{w}')
                else:  # karaoke: whole line visible, spoken words switch to highlight colour
                    parts.append(f'{{\\1c{base}\\t({s0},{s0 + 80},\\1c{hl})}}{w}')
                k += 1
            out_rows.append(' '.join(parts))
        ev.append(f'Dialogue: 0,{ass_time(a)},{ass_time(b)},Default,,0,0,0,,' + r'\N'.join(out_rows))
    return ev

def ov_path(j): return os.path.join(jdir(j), 'overlays.json')
def get_ovs(j):
    p = ov_path(j)
    return json.load(open(p, encoding='utf-8')) if os.path.exists(p) else []

OV_BLUR = []
def _rr(W, H, r):
    """ASS drawing path: rectangle W x H with rounded corners r."""
    r = max(0.0, min(r, W / 2, H / 2))
    if r < 1: return f'm 0 0 l {W:.0f} 0 {W:.0f} {H:.0f} 0 {H:.0f}'
    c = r * .448
    return (f'm {r:.1f} 0 l {W-r:.1f} 0 b {W-c:.1f} 0 {W:.1f} {c:.1f} {W:.1f} {r:.1f} l {W:.1f} {H-r:.1f} '
            f'b {W:.1f} {H-c:.1f} {W-c:.1f} {H:.1f} {W-r:.1f} {H:.1f} l {r:.1f} {H:.1f} b {c:.1f} {H:.1f} 0 {H-c:.1f} 0 {H-r:.1f} '
            f'l 0 {r:.1f} b 0 {c:.1f} {c:.1f} 0 {r:.1f} 0')
def ov_blur_vf():
    """Real blur of the original text area for boxes in 'blur' mode. Boxes at the same height are
    merged into ONE blur band (union rect, many time ranges) - one filter per band keeps render fast."""
    groups = []
    for (x, y, bw, bh, a, b, W0, H0) in sorted(OV_BLUR, key=lambda r: r[1]):
        for g in groups:
            if (abs((g['y'] + g['h'] / 2) - (y + bh / 2)) < min(g['h'], bh) * .5 and max(g['y'] + g['h'], y + bh) - min(g['y'], y) <= min(g['h'], bh) * 1.6
                    and min(g['x'] + g['w'], x + bw) - max(g['x'], x) > -min(g['h'], bh)):
                x2, y2 = max(g['x'] + g['w'], x + bw), max(g['y'] + g['h'], y + bh)
                g['x'], g['y'] = min(g['x'], x), min(g['y'], y); g['w'], g['h'] = x2 - g['x'], y2 - g['y']
                g['t'].append((a, b)); break
        else:
            groups.append({'x': x, 'y': y, 'w': bw, 'h': bh, 't': [(a, b)], 'W': W0, 'H': H0})
    out = ''
    for i, g in enumerate(groups[:40]):
        ts = sorted(g['t']); m = []
        for a, b in ts:
            if m and a <= m[-1][1] + .05: m[-1][1] = max(m[-1][1], b)
            else: m.append([a, b])
        en = '+'.join(f'between(t,{a:.2f},{b:.2f})' for a, b in m)
        X, Y = max(0, int(g['x']) // 2 * 2), max(0, int(g['y']) // 2 * 2)
        W, H = max(8, min(int(g['w']), g['W'] - X) // 2 * 2), max(8, min(int(g['h']), g['H'] - Y) // 2 * 2)
        rad = max(1, min(20, H // 4 - 1, W // 4 - 1))
        out += (f"split[oa{i}][ob{i}];[ob{i}]crop={W}:{H}:{X}:{Y},boxblur={rad}:3[oc{i}];"
                f"[oa{i}][oc{i}]overlay={X}:{Y}:enable='{en}',")
    return out

def build_overlay_ass(path, ovs, w, h, t0=None):
    """Manual text boxes. x/y/w/h are fractions of the SOURCE picture, so this file is burned
    before crop/reframe and the box stays glued to the burned-in text it covers.
    t0: render only boxes visible at that time (preview), shown for the whole clip."""
    ev = []; OV_BLUR.clear()
    for o in ovs:
        a, b = float(o.get('start', 0)), float(o.get('end', 0))
        txt = (o.get('text') or '').strip()
        if (not txt and float(o.get('bgOpacity', .75)) <= 0) or b <= a: continue
        if t0 is not None:
            if not (a <= t0 < b): continue
            a, b = 0, 100
        x, y = float(o.get('x', .1)) * w, float(o.get('y', .1)) * h
        bw, bh = max(4.0, float(o.get('w', .3)) * w), max(4.0, float(o.get('h', .2)) * h)
        lines = [l.strip() for l in txt.replace('\\', '/').replace('{', '(').replace('}', ')').split('\n')]
        tight = bool(o.get('auto')) and txt
        if tight and o.get('fit') == 'text' and not o.get('moved'):
            # user dragged / resized the box in the editor -> its centre no longer matches the OCR box
            ux, uy = float(o.get('x', 0)) + float(o.get('w', 0)) / 2, float(o.get('y', 0)) + float(o.get('h', 0)) / 2
            gx, gy = float(o['ox']) + float(o['ow']) / 2, float(o['oy']) + float(o['oh']) / 2
            if abs(ux - gx) > .03 or abs(uy - gy) > .02: o = {**o, 'moved': True}
        if tight and o.get('moved'):
            tight = False  # honour the box exactly where the user put it (same as the editor preview)
        if tight:
            # cover the original text only, just big enough for the Vietnamese line(s)
            if o.get('fit') == 'text':
                ox, oy, ow, oh = (float(o[k]) for k in ('ox', 'oy', 'ow', 'oh')); lh = float(o.get('lh') or oh)
            else:  # 1.9.0 items: box was padded 15% each side
                oh = float(o.get('h', .1)) / 1.3; oy = float(o.get('y', 0)) + oh * .15; ow = 0; ox = float(o.get('x', 0)) + float(o.get('w', 0)) / 2
                lh = oh / max(1, len(lines))
            ox, oy, ow, oh, lh = ox * w, oy * h, ow * w, oh * h, lh * h
            cx, cy = ox + ow / 2, oy + oh / 2
            if o.get('kind') == 'dialogue' and len(lines) > 1 and sum(len(l) for l in lines) * lh * .82 * .5 < w * .9:
                lines = [' '.join(lines)]
            n = len(lines); longest = max(1, max(len(l) for l in lines))
            fs = lh * .82 * float(o.get('scale', 1))
            fs = min(fs, w * .94 / (longest * .5))
            tw, th = longest * fs * .5 + fs * .7, n * fs * 1.18 + fs * .35
            bw, bh = max(ow + lh * .2, tw), max(oh + lh * .2, th)
            x, y = min(max(0, cx - bw / 2), w - bw), min(max(0, cy - bh / 2), h - bh)
            fs = int(max(8, fs))
        if not tight:
            n = max(1, len(lines)); longest = max(1, max(len(l) for l in lines))
            fs = int(max(8, min(bh / n / 1.3, bw / longest / 0.55) * float(o.get('scale', 1))))
        bg = ass_color(o.get('bg', '#000000'), 1.0)[4:]; ba = int(round((1 - float(o.get('bgOpacity', .75))) * 255))
        col = ass_color(o.get('color', '#FFFFFF'), 1.0)[4:]
        al = {'left': 4, 'center': 5, 'right': 6}.get(o.get('align', 'center'), 5)
        tx = x + {4: bw * .05, 5: bw / 2, 6: bw * .95}[al]
        mode = o.get('mode') or 'box'
        if mode == 'edge':
            y = h * .03 if y + bh / 2 < h / 2 else h - bh - h * .03
        if mode == 'blur': OV_BLUR.append((x, y, bw, bh, a, b, w, h))
        pp = float(o.get('pad', 0)) * h / 1080; rr_ = float(o.get('radius', 0)) * h / 1080
        if mode in ('box', 'edge') and float(o.get('bgOpacity', .75)) > 0:
            ev.append(f'Dialogue: 0,{ass_time(a)},{ass_time(b)},Box,,0,0,0,,{{\\an7\\pos({x-pp:.0f},{y-pp:.0f})\\1c&H{bg}&\\1a&H{ba:02X}&\\bord0\\shad0\\p1}}'
                      + _rr(bw + 2 * pp, bh + 2 * pp, rr_) + '{\\p0}')
        fnm = re.sub(r'[{}\\\\]', '', str(o.get('font') or 'Arial'))
        if txt: ev.append(f'Dialogue: 1,{ass_time(a)},{ass_time(b)},Note,,0,0,0,,{{\\an{al}\\pos({tx:.0f},{y + bh / 2:.0f})\\fn{fnm}\\fs{fs}\\1c&H{col}&' + ('\\b0\\bord0\\shad0\\q2' if tight else '') + (f'\\bord{max(1.5, fs * .09 * float(o.get("bordW", 1))):.1f}\\3c&H{ass_color(o.get("bord") or "#000000", 1.0)[4:]}&\\shad1' if (o.get('bord') or mode in ('outline', 'blur')) and float(o.get('bordW', 1)) > 0 else '') + '}' + r'\N'.join(lines))
    font = (ovs[0].get('font') if ovs else None) or 'Arial'
    hdr = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {w}
PlayResY: {h}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Box,Arial,20,&H00000000,&H00000000,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1
Style: Note,{font},40,&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,{max(1, h / 400):.1f},0,5,0,0,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    open(path, 'w', encoding='utf-8-sig').write(hdr + '\n'.join(ev) + '\n')
    return bool(ev)

# ---------------- on-screen text: detect (local OCR) + read/translate (Gemini) ----------------
OCR_ENGINE = None
def ocr_engine():
    global OCR_ENGINE
    if OCR_ENGINE is None:
        try: from rapidocr_onnxruntime import RapidOCR
        except ImportError:
            subprocess.run([sys.executable, '-m', 'pip', 'install', 'rapidocr_onnxruntime'], check=False)
            try: from rapidocr_onnxruntime import RapidOCR
            except ImportError: raise RuntimeError('Thiếu thư viện nhận chữ (rapidocr_onnxruntime). Chạy lại Cai_dat.bat hoặc bấm Cập nhật.')
        OCR_ENGINE = RapidOCR()
    return OCR_ENGINE

def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1]); x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0

def _sim(a, b):
    import difflib
    return difflib.SequenceMatcher(None, a, b).ratio()

def ocr_scan(j, step=0.5, W=960):
    """Sample frames, OCR them, track same text in same place -> [{t0,t1,box(px),text,crop(jpeg bytes),bg}]"""
    import numpy as np
    from PIL import Image
    import io
    d = jdir(j); total, w0, h0 = probe(os.path.join(d, 'input.mp4'))
    H = int(round(h0 * W / w0 / 2)) * 2
    eng = ocr_engine()
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', 'input.mp4', '-vf', f'fps={1 / step},scale={W}:{H}', '-f', 'rawvideo',
                          '-pix_fmt', 'rgb24', '-'], cwd=d, stdout=subprocess.PIPE)
    fsz = W * H * 3; k = 0; prev = None; prev_res = []
    tracks, done = [], []
    try:
        while True:
            check(j)
            raw = p.stdout.read(fsz)
            if len(raw) < fsz: break
            t = k * step; k += 1
            fr = np.frombuffer(raw, np.uint8).reshape(H, W, 3)
            small = fr[::8, ::8].astype(np.int16)
            if prev is not None and np.abs(small - prev).mean() < 1.5: res = prev_res  # frame unchanged
            else:
                out, _ = eng(fr)
                res = []
                for pts, txt, sc in (out or []):
                    txt = (txt or '').strip(); sc = float(sc)
                    xs = [q[0] for q in pts]; ys = [q[1] for q in pts]
                    bx = (min(xs), min(ys), max(xs), max(ys))
                    if sc < 0.45 or (bx[3] - bx[1]) < H * 0.018 or not re.search(r'\w', txt): continue
                    if re.fullmatch(r'[\d\W_]+', txt): continue  # only numbers / symbols
                    res.append((bx, txt, sc))
            prev, prev_res = small, res
            for bx, txt, sc in res:
                best = None
                for tr in tracks:
                    if _iou(tr['box'], bx) > 0.5 and _sim(tr['text'], txt) > 0.7: best = tr; break
                if best:
                    best['t1'] = t + step; best['n'] += 1; best['seen'] = t
                    best['ubox'] = (min(best['ubox'][0], bx[0]), min(best['ubox'][1], bx[1]), max(best['ubox'][2], bx[2]), max(best['ubox'][3], bx[3]))
                    best['texts'][txt] = best['texts'].get(txt, 0) + 1
                    if sc > best['sc']: best['sc'] = sc; best['text'] = txt; best['box'] = bx; best['_fr'] = fr
                else:
                    tracks.append({'t0': t, 't1': t + step, 'box': bx, 'ubox': bx, 'text': txt, 'texts': {txt: 1}, 'sc': sc,
                                   'n': 1, 'seen': t, '_fr': fr})
            keep = []
            for tr in tracks:
                if t - tr['seen'] > step * 2.1: done.append(tr)  # gone (allow one missed frame)
                else: keep.append(tr)
            tracks = keep
            if k % 4 == 0: status(j, progress=int(min(t / total, 1) * 60), msg=f'Đang dò chữ trên hình... {fmt_t(t)}/{fmt_t(total)}')
    finally:
        try: p.kill()
        except Exception: pass
    done += tracks
    items = []
    for tr in done:
        if tr['n'] < 2: continue
        tr['text'] = max(tr['texts'].items(), key=lambda kv: (kv[1], len(kv[0])))[0]
        items.append(tr)
    return items, total, W, H, w0, h0

def fmt_t(x): return f'{int(x // 60)}:{int(x % 60):02d}'

def _crop_jpeg(fr, bx, W, H, pad=0.35):
    from PIL import Image
    import io
    bh = bx[3] - bx[1]; pd = bh * pad
    x1, y1 = max(0, int(bx[0] - pd)), max(0, int(bx[1] - pd)); x2, y2 = min(W, int(bx[2] + pd)), min(H, int(bx[3] + pd))
    im = Image.fromarray(fr[y1:y2, x1:x2])
    if im.height < 48: im = im.resize((int(im.width * 48 / im.height), 48))
    b = io.BytesIO(); im.save(b, 'JPEG', quality=88); return b.getvalue()

def _ring_color(fr, bx, W, H):
    import numpy as np
    bh = bx[3] - bx[1]; m = max(3, int(bh * 0.25))
    x1, y1, x2, y2 = int(bx[0]), int(bx[1]), int(bx[2]), int(bx[3])
    parts = [fr[max(0, y1 - m):y1, x1:x2], fr[y2:min(H, y2 + m), x1:x2], fr[y1:y2, max(0, x1 - m):x1], fr[y1:y2, x2:min(W, x2 + m)]]
    px = np.concatenate([q.reshape(-1, 3) for q in parts if q.size]) if any(q.size for q in parts) else None
    if px is None or not len(px): return '#000000', 1e9
    med = np.median(px, 0); spread = float(np.abs(px - med).mean())
    return '#%02X%02X%02X' % tuple(int(v) for v in med), spread

def ocr_group(items):
    """Merge lines that belong to one block (e.g. a recipe list): overlapping time, stacked closely, x-overlap."""
    items = sorted(items, key=lambda x: (x['ubox'][1], x['t0']))
    groups = []
    for it in items:
        b = it['ubox']; lh = b[3] - b[1]; hit = None
        for g in groups:
            gb = g['ubox']; glh = g['lh']
            same_time = abs(g['t0'] - it['t0']) < 0.8 and abs(g['t1'] - it['t1']) < 0.8
            gap = b[1] - gb[3]
            xov = min(b[2], gb[2]) - max(b[0], gb[0])
            if same_time and -lh * 0.3 < gap < max(lh, glh) * 0.9 and xov > -lh and abs(lh - glh) < max(lh, glh) * 0.45:
                hit = g; break
        if hit:
            hit['lines'].append(it); gb = hit['ubox']
            hit['ubox'] = (min(gb[0], b[0]), min(gb[1], b[1]), max(gb[2], b[2]), max(gb[3], b[3]))
            hit['t0'] = min(hit['t0'], it['t0']); hit['t1'] = max(hit['t1'], it['t1'])
        else:
            groups.append({'lines': [it], 'ubox': b, 't0': it['t0'], 't1': it['t1'], 'lh': lh})
    for g in groups:
        g['lines'].sort(key=lambda x: x['ubox'][1])
        g['text'] = '\n'.join(x['text'] for x in g['lines'])
        best = max(g['lines'], key=lambda x: x['sc']); g['_fr'] = best['_fr']
    return groups

def ocr_classify(groups, H, total):
    """Find recurring subtitle bands (many short, changing items at the same height). A video may move its
    subtitle row part-way through (e.g. y=0.60 for the intro, 0.67 later) -> every busy row counts."""
    cand = [g for g in groups if (g['t1'] - g['t0']) < 12 and len(g['lines']) <= 2]
    bands = []
    if cand:
        buckets = {}
        for g in cand:
            cy = (g['ubox'][1] + g['ubox'][3]) / 2 / H; buckets.setdefault(round(cy / 0.03), []).append(g)
        used = set()
        for kb in sorted(buckets, key=lambda k: -len(buckets[k])):
            if kb in used: continue
            near = [g for k in (kb - 1, kb, kb + 1) if k not in used for g in buckets.get(k, [])]
            if len(near) >= 4 and sum(g['t1'] - g['t0'] for g in near) > min(8, total * 0.08):
                used.update((kb - 1, kb, kb + 1))
                cys = sorted((g['ubox'][1] + g['ubox'][3]) / 2 / H for g in near)
                bands.append((cys[0] - 0.02, cys[-1] + 0.02))
    for g in groups:
        cy = (g['ubox'][1] + g['ubox'][3]) / 2 / H
        g['kind'] = 'dialogue' if any(lo <= cy <= hi for lo, hi in bands) and (g['t1'] - g['t0']) < 15 and len(g['lines']) <= 2 else 'caption'
    if not bands: return None
    return (min(x[0] for x in bands), max(x[1] for x in bands))

LANG_NAMES = {'vi': 'Vietnamese', 'en': 'English', 'ja': 'Japanese', 'ko': 'Korean', 'zh': 'Chinese', 'th': 'Thai', 'id': 'Indonesian',
              'fr': 'French', 'de': 'German', 'es': 'Spanish', 'ru': 'Russian'}

def ocr_translate(j, key, model, target, groups, W, H, counter):
    from google.genai import types
    m = meta(j); notes = m.get('notes') or ''
    tl = LANG_NAMES.get(target, target)
    head = (f"You read text burned into frames of a video and translate it into {tl}.\n"
            f"Video notes (context, glossary — follow them):\n{notes[:1500]}\n\n"
            "For each numbered image: the image is a crop around the text, and 'OCR draft' is a rough machine reading (may have wrong characters).\n"
            "1) Read the REAL text in the image (fix the OCR draft; keep line breaks).\n"
            f"2) Translate into natural, concise {tl}. Cooking/food context when relevant. Keep numbers and units (g, ml, kg, phút...). "
            "Keep the same number of lines for lists. Subtitles: short, spoken style.\n"
            "3) Set drop=true if it is a channel logo / watermark / username / brand stamp / text printed on an appliance, button, control panel, package, bottle or product label (e.g. rice cooker buttons 煮饭 保温 预约) / unreadable noise / already in the target language.\n"
            'Return ONLY a JSON array: [{"i": <number>, "src": "<real text>", "tgt": "<translation>", "drop": false}]')
    B = 20; calls = 0
    for s in range(0, len(groups), B):
        check(j)
        batch = groups[s:s + B]
        status(j, progress=62 + int(s / max(1, len(groups)) * 33), msg=f'Gemini đang đọc + dịch chữ {s + 1}-{s + len(batch)}/{len(groups)}...')
        parts = [head]
        for n, g in enumerate(batch):
            parts.append(f"\n#{n} ({g['kind']}) OCR draft: {g['text']}")
            parts.append(types.Part.from_bytes(data=_crop_jpeg(g['_fr'], g['ubox'], W, H), mime_type='image/jpeg'))
        try:
            res = gem_call(key, model, parts, True, 0.2); calls += 1
        except Exception as e:
            if any(x in str(e) for x in ('API_KEY_INVALID', 'PERMISSION_DENIED', 'API key not valid')): raise RuntimeError(explain_key_error('Gemini', e))
            print('OCR gemini image batch failed, text only:', str(e)[:200])
            txt = head.replace('numbered image', 'numbered item').replace("the image is a crop around the text, and ", '') + '\n' + \
                  '\n'.join(f"#{n} ({g['kind']}) OCR draft: {g['text']}" for n, g in enumerate(batch))
            res = gem_call(key, model, txt, True, 0.2); calls += 1
        if isinstance(res, dict): res = next((v for v in res.values() if isinstance(v, list)), [])
        for r in res or []:
            try: g = batch[int(r.get('i'))]
            except Exception: continue
            g['src'] = (r.get('src') or g['text']).strip(); g['tgt'] = (r.get('tgt') or '').strip(); g['drop'] = bool(r.get('drop'))
    counter[0] += calls

def do_ocr(j, key, model, target, opts):
    status(j, step='ocr', progress=1, msg='Đang tải bộ nhận chữ (lần đầu ~30 giây)...')
    items, total, W, H, w0, h0 = ocr_scan(j)
    keep_static = bool(opts.get('keepStatic'))
    items = [x for x in items if keep_static or (x['t1'] - x['t0']) < total * 0.9]  # logo / watermark for the whole video
    groups = ocr_group(items)
    band = ocr_classify(groups, H, total)
    status(j, progress=61, msg=f'Tìm thấy {len(groups)} đoạn chữ. Đang gửi Gemini đọc + dịch...')
    counter = [0]
    if groups: ocr_translate(j, key, model, target, groups, W, H, counter)
    out = []
    for g in groups:
        tgt = g.get('tgt', '')
        if g.get('drop') or not tgt: continue
        if opts.get('subsOnly') and g.get('kind') != 'dialogue': continue
        x1, y1, x2, y2 = g['ubox']; bh = y2 - y1; bw = x2 - x1
        n = max(1, tgt.count('\n') + 1); lh = bh / max(1, len(g['lines']))
        pv, ph = bh * 0.15, bh * 0.15 + lh * 0.25
        # Vietnamese is longer than Chinese: widen the box so the font can stay close to the original size
        longest = max(len(l) for l in tgt.split('\n'))
        need = longest * 0.52 * lh * 0.8
        nw = min(W * 0.96, max(bw + 2 * ph, need)); cx = (x1 + x2) / 2
        nx1 = min(max(0, cx - nw / 2), W - nw); ny1 = max(0, y1 - pv); ny2 = min(H, y2 + pv)
        if g['kind'] == 'dialogue': bg, op = '#000000', 1.0
        else:
            bg, spread = _ring_color(g['_fr'], g['ubox'], W, H)
            op = 1.0 if spread < 18 else 0.88
            if spread >= 18: bg = '#000000'
        r_, g_, b_ = (int(bg[k:k + 2], 16) for k in (1, 3, 5))
        col = '#000000' if (0.299 * r_ + 0.587 * g_ + 0.114 * b_) > 150 else '#FFFFFF'
        out.append({'start': round(g['t0'], 2), 'end': round(g['t1'], 2), 'text': tgt, 'src': g.get('src', g['text']),
                    'x': round(nx1 / W, 4), 'y': round(ny1 / H, 4), 'w': round(nw / W, 4), 'h': round((ny2 - ny1) / H, 4),
                    'color': col, 'bg': bg, 'bgOpacity': op, 'scale': 1, 'align': 'center', 'kind': g['kind'], 'auto': True,
                    'fit': 'text', 'ox': round(x1 / W, 4), 'oy': round(y1 / H, 4), 'ow': round(bw / W, 4), 'oh': round(bh / H, 4), 'lh': round(lh / H, 4)})
    out.sort(key=lambda o: o['start'])
    # frames are sampled every 0.5 s -> widen each item by half a step, join near-touching subtitle lines
    for o in out: o['start'] = round(max(0, o['start'] - 0.3), 2); o['end'] = round(min(total, o['end'] + 0.3), 2)
    dia = [o for o in out if o['kind'] == 'dialogue']
    for a_, b_ in zip(dia, dia[1:]):
        if b_['start'] - a_['end'] < 0.8: a_['end'] = b_['start']
    manual = [o for o in get_ovs(j) if not o.get('auto')]
    st = (opts or {}).get('style') or {}  # user's saved default look for auto text
    if st:
        for o in out: o.update({k: v for k, v in st.items() if v not in (None, '')})
    json.dump(manual + out, open(ov_path(j), 'w', encoding='utf-8'), ensure_ascii=False, indent=0)
    nd = sum(o['kind'] == 'dialogue' for o in out)
    meta(j, ocr={'dialogue': bool(band and nd), 'band': band and [round(band[0], 3), round(band[1], 3)], 'n': len(out),
                 'nDialogue': nd, 'calls': counter[0], 'at': time.time()})
    status(j, step='ocr_done', progress=100,
           msg=f'Xong! Đã dịch {len(out)} đoạn chữ trên hình ({nd} phụ đề gốc, {len(out) - nd} chữ khác) · {counter[0]} lượt gọi Gemini.')

def ovs_for_render(ovs, opt, w0, h0, m):
    """Pick overlays to burn: drop auto boxes cropped away; handle OCR-dialogue vs whisper subs (never both)."""
    use_ocr = opt.get('ocrDialogue')
    if use_ocr is None: use_ocr = bool((m.get('ocr') or {}).get('dialogue'))
    burn = opt.get('burn', True)
    bx = crop_box(opt, w0, h0); out = []
    for o in ovs:
        if o.get('auto') and bx:
            l, t_, cw, ch = bx[0] / w0, bx[1] / h0, bx[2] / w0, bx[3] / h0
            ox, oy, ow, oh = float(o.get('x', 0)), float(o.get('y', 0)), float(o.get('w', 0)), float(o.get('h', 0))
            if ox + ow <= l or ox >= l + cw or oy + oh <= t_ or oy >= t_ + ch: continue  # fully in the removed zone
        if o.get('auto') and o.get('kind') == 'dialogue' and not use_ocr:
            if not burn: continue
            o = {**o, 'text': ' ', 'bgOpacity': 1.0}  # just hide the original sub; whisper subs show
        out.append(o)
    return out, bool(use_ocr)

def split_sub(text, maxc):
    """Split text into chunks <= maxc chars, preferring sentence / clause boundaries."""
    text = ' '.join((text or '').split())
    if maxc <= 0 or len(text) <= maxc: return [text]
    parts = re.split(r'(?<=[.!?…。！？])\s+', text)
    out = []
    for p in parts:
        if len(p) <= maxc: out.append(p); continue
        clauses = re.split(r'(?<=[,;:，、；：])\s+', p)
        cur = ''
        for c in clauses:
            if len(c) > maxc:  # still too long -> split by words
                if cur: out.append(cur); cur = ''
                w = ''
                for word in c.split(' '):
                    if w and len(w) + 1 + len(word) > maxc: out.append(w); w = word
                    else: w = (w + ' ' + word).strip()
                cur = w
            elif cur and len(cur) + 1 + len(c) > maxc: out.append(cur); cur = c
            else: cur = (cur + ' ' + c).strip()
        if cur: out.append(cur)
    # merge tiny tails (<12 chars) into the previous chunk when it still fits loosely
    res = []
    for c in out:
        if res and len(c) < 12 and len(res[-1]) + len(c) + 1 <= maxc * 1.25: res[-1] += ' ' + c
        else: res.append(c)
    return res

def stabilize(items, min_dur=1.2, gap=0.3):
    """Stop subtitles from flickering: sort, no overlaps, each cue on screen >= min_dur
    (borrowing from the following silence), and tiny gaps between cues closed."""
    its = sorted([list(it) for it in items if (it[2] or '').strip()], key=lambda x: x[0])
    out = []
    for k, it in enumerate(its):
        nxt = its[k + 1][0] if k + 1 < len(its) else None
        if out and it[0] < out[-1][1]: it[0] = out[-1][1]
        if it[1] - it[0] < min_dur:
            it[1] = it[0] + min_dur if nxt is None else min(it[0] + min_dur, max(nxt, it[1]))
        if nxt is not None and it[1] > nxt: it[1] = nxt
        if nxt is not None and 0 < nxt - it[1] < gap: it[1] = nxt
        # still a blink (squeezed by the next cue) -> merge into the previous cue when it's adjacent
        if out and it[1] - it[0] < 0.5 and it[0] - out[-1][1] < 0.05:
            out[-1][1] = it[1]; out[-1][2] = out[-1][2] + ' ' + it[2]
            if len(out[-1]) >= 5 and len(it) >= 5: out[-1][4] = it[4]
            continue
        if it[1] - it[0] < 0.05: continue
        out.append(it)
    return [tuple(x) for x in out]

def split_items(items, maxc):
    out = []
    for it in items:
        a, b, t = it[0], it[1], it[2]
        sa, sb = (it[3], it[4]) if len(it) >= 5 else (a, b)
        ch = split_sub(t, maxc)
        if len(ch) == 1: out.append((a, b, ch[0], sa, sb)); continue
        tot = sum(len(c) for c in ch); x = a; sx = sa
        for k, c in enumerate(ch):
            last = k == len(ch) - 1
            y = b if last else x + (b - a) * len(c) / tot
            sy = sb if last else sx + (sb - sa) * len(c) / tot
            out.append((x, y, c, sx, sy)); x = y; sx = sy
    return out

ASPECTS = {'16:9': (16, 9), '9:16': (9, 16), '1:1': (1, 1), '4:5': (4, 5)}

def frame_dims(opt, w, h):
    """Output size for the chosen aspect. Short side = min(1080, source short side), even numbers."""
    fr = opt.get('frame') or {}
    a = ASPECTS.get(fr.get('aspect'))
    if not a: return w, h
    short = min(1080, min(w, h))
    if a[0] >= a[1]: H_ = short; W_ = short * a[0] / a[1]
    else: W_ = short; H_ = short * a[1] / a[0]
    return int(W_) // 2 * 2, int(H_) // 2 * 2

def reframe_vf(opt, w, h):
    fr = opt.get('frame') or {}
    W_, H_ = frame_dims(opt, w, h)
    if (W_, H_) == (w, h) and fr.get('aspect') not in ASPECTS: return ''
    fit = fr.get('fit', 'blur'); x = max(0.0, min(1.0, float(fr.get('x', 50)) / 100))
    if fit == 'crop':
        return f"scale={W_}:{H_}:force_original_aspect_ratio=increase,crop={W_}:{H_}:(iw-{W_})*{x:.3f}:(ih-{H_})/2,setsar=1,"
    if fit == 'pad':
        return f"scale={W_}:{H_}:force_original_aspect_ratio=decrease,pad={W_}:{H_}:(ow-iw)/2:(oh-ih)/2:black,setsar=1,"
    # blurred background (cheap: blur at 1/4 size, then upscale)
    return (f"split[rf0][rf1];[rf0]scale={W_ // 4 // 2 * 2}:{H_ // 4 // 2 * 2}:force_original_aspect_ratio=increase,"
            f"crop={W_ // 4 // 2 * 2}:{H_ // 4 // 2 * 2},boxblur=10:2,scale={W_}:{H_},eq=brightness=-0.08[rbg];"
            f"[rf1]scale={W_}:{H_}:force_original_aspect_ratio=decrease[rfg];[rbg][rfg]overlay=(W-w)/2:(H-h)/2,setsar=1,")

def crop_box(opt, w, h):
    c = opt.get('crop') or {}
    if not c.get('on'): return None
    g = lambda k: max(0.0, min(45.0, float(c.get(k, 0)))) / 100
    l, r, t_, b = int(w * g('left')) // 2 * 2, int(w * g('right')) // 2 * 2, int(h * g('top')) // 2 * 2, int(h * g('bottom')) // 2 * 2
    cw, ch = (w - l - r) // 2 * 2, (h - t_ - b) // 2 * 2
    if cw < 64 or ch < 64 or (l, r, t_, b) == (0, 0, 0, 0): return None
    return l, t_, cw, ch

def crop_vf(opt, w, h):
    bx = crop_box(opt, w, h)
    return f'crop={bx[2]}:{bx[3]}:{bx[0]}:{bx[1]},' if bx else ''

def blur_vf(opt, vh):
    bl = opt.get('blur') or {}
    if not bl.get('on'): return ''
    h = max(2, min(60, float(bl.get('height', 12)))) / 100
    pos = max(0, min(95, float(bl.get('bottom', 4)))) / 100
    top = max(0.0, 1 - pos - h)
    ch = max(4, int(vh * h) // 2 * 2)            # band height in px (even)
    y = int(vh * top) // 2 * 2
    # boxblur radius must be <= half of the plane size (chroma plane is half height for yuv420)
    lr = max(1, min(int(bl.get('strength', 35)), ch // 2 - 1))
    cr = max(1, min(lr, ch // 4 - 1))
    return (f"split[v0][v1];[v1]crop=iw:{ch}:0:{y},boxblur=luma_radius={lr}:luma_power=2:chroma_radius={cr}:chroma_power=2[bl];"
            f"[v0][bl]overlay=0:{y},")

def srt_time(x):
    ms = int(round(x * 1000)); return f'{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}'

# ---------------- 4. TTS + render ----------------
def _find_vieneu_py():
    import importlib.util
    if importlib.util.find_spec('vieneu'): return sys.executable          # same env (portable install)
    old = os.path.join(ROOT, '..', 'srt2voice', '.venv-vieneu', 'Scripts', 'python.exe')
    return old if os.path.exists(old) else ''
VIENEU_PY = _find_vieneu_py()

class VieNeu:
    """Keeps one VieNeu worker process alive (model loads once, ~10s)."""
    def __init__(self): self.p = None; self.lock = threading.Lock(); self.voices = None
    def available(self): return bool(VIENEU_PY) and os.path.exists(VIENEU_PY)
    def _start(self):
        if self.p and self.p.poll() is None: return
        self.p = subprocess.Popen([VIENEU_PY, os.path.join(ROOT, 'vieneu_worker.py')], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding='utf-8',
                                  creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        r = json.loads(self.p.stdout.readline() or '{}')
        if not r.get('ready'): raise RuntimeError('VieNeu không khởi động được')
    def call(self, req):
        with self.lock:
            self._start()
            self.p.stdin.write(json.dumps(req, ensure_ascii=False) + '\n'); self.p.stdin.flush()
            line = self.p.stdout.readline()
            if not line: self.p = None; raise RuntimeError('VieNeu bị dừng đột ngột')
            r = json.loads(line)
            if not r.get('ok'): raise RuntimeError('VieNeu lỗi: ' + r.get('error', ''))
            return r
    def list(self):
        if self.voices is None: self.voices = self.call({'cmd': 'voices'})['voices']
        return self.voices
VIENEU = VieNeu()

def tts_vieneu(text, out, voice, rate, pitch):
    raw = out + '.raw.wav'
    VIENEU.call({'cmd': 'synth', 'text': text, 'voice': voice, 'out': raw})
    r = 1 + int(rate.rstrip('%')) / 100; p = int(pitch.rstrip('Hz'))
    af = []
    if p: f = 2 ** (p / 120); af += [f'asetrate=48000*{f:.4f}', 'aresample=48000']; r /= f
    if abs(r - 1) > 0.01: af.append(f'atempo={max(0.5, min(2.0, r)):.3f}')
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', raw] + (['-af', ','.join(af)] if af else []) + [out], check=True)
    os.remove(raw)

def _sys_dns():
    # aiodns (c-ares) can't read Windows DNS on some networks -> use the OS resolver like browsers do
    try:
        import aiohttp.resolver as r, aiohttp.connector as c
        r.DefaultResolver = c.DefaultResolver = r.ThreadedResolver
    except Exception: pass
_sys_dns()

async def _tts(text, out, voice, rate, pitch):
    import edge_tts
    await edge_tts.Communicate(text, voice, rate=rate, pitch=pitch).save(out)

def tts(text, out, voice, rate, pitch, on_wait=None, cancel=None):
    if voice.startswith('vieneu:'):
        return tts_vieneu(text, out, voice[7:], rate, pitch)
    for attempt in range(25):
        try:
            asyncio.run(_tts(text, out, voice, rate, pitch))
            if os.path.exists(out) and os.path.getsize(out) > 500: return
            raise RuntimeError('file rỗng')
        except Exception as e:
            if attempt == 24: raise RuntimeError(f'Edge TTS lỗi liên tục: {e}')
            if on_wait: on_wait(attempt)
            for _ in range(min(4 + attempt * 4, 60)):
                if cancel: cancel()
                time.sleep(1)

def do_render(j, opt):
    d = jdir(j); segs = [s for s in get_segs(j) if (s.get('tgt') or '').strip()]
    voice_ocr = bool(opt.get('voiceOcr'))
    if voice_ocr:  # read the translated ON-SCREEN subtitles, each one at the moment it appears
        segs = sorted(({'start': float(x['start']), 'end': float(x['end']), 'tgt': ' '.join((x.get('text') or '').split())}
                       for x in get_ovs(j) if x.get('auto') and x.get('kind') == 'dialogue' and not x.get('noVoice') and (x.get('text') or '').strip()), key=lambda x: x['start'])
        if not segs: raise RuntimeError('Chưa có phụ đề trên hình nào được dịch. Bấm 🔎 Tự dịch chữ trên hình trước.')
    if not segs and not get_ovs(j): raise RuntimeError('Chưa có câu nào được dịch')
    src = os.path.join(d, 'input.mp4'); total, w0, h0 = probe(src)
    _bx = crop_box(opt, w0, h0); w, h = (_bx[2], _bx[3]) if _bx else (w0, h0)
    voice = opt.get('voice', 'vi-VN-NamMinhNeural')
    rate = f"{int(opt.get('rate', 0)):+d}%"; pitch = f"{int(opt.get('pitch', 0)):+d}Hz"
    maxspeed = float(opt.get('maxSpeed', 1.6)); dub = opt.get('dub', True)
    tdir = os.path.join(d, 'tts'); os.makedirs(tdir, exist_ok=True)
    SR = 24000
    items = []; spans = []
    if dub:
        buf = array.array('h', bytes(2 * int((total + 2) * SR)))
        # Group lines that belong to the SAME sentence into one speech unit, so a sentence that the
        # transcriber split across two lines ("... cắn một" | "miếng vừa ...") is read in one breath.
        END = re.compile(r'[.!?…。！？]["”’»)\]]*\s*$')
        units, cur = [], []
        for k, s in enumerate(segs):
            cur.append(k)
            nxt_start = segs[k + 1]['start'] if k + 1 < len(segs) else None
            long_unit = segs[cur[-1]]['end'] - segs[cur[0]]['start'] > 30 or len(cur) >= 4
            gap = (nxt_start - s['end']) if nxt_start is not None else 99
            if voice_ocr or END.search(s['tgt'].strip()) or nxt_start is None or long_unit or gap > 2.5:
                units.append(cur); cur = []
        if cur: units.append(cur)
        tag = re.sub(r'[^\w]', '', f"{voice}{rate}{pitch}")
        ext = 'wav' if voice.startswith('vieneu:') else 'mp3'
        done = 0
        for u, idxs in enumerate(units):
            check(j)
            first, last = segs[idxs[0]], segs[idxs[-1]]
            text = ' '.join(segs[k]['tgt'].strip() for k in idxs)
            nxt = segs[idxs[-1] + 1]['start'] if idxs[-1] + 1 < len(segs) else total
            start = first['start']
            slot = max(nxt - start - 0.08, 0.4)
            mp3 = os.path.join(tdir, f"u{idxs[0]}_{__import__('hashlib').md5((text + voice).encode()).hexdigest()[:10]}_{tag}.{ext}")
            status(j, step='render', progress=int(done / len(segs) * 80),
                   msg=('Đang tải model VieNeu (lần đầu ~10-60 giây)...' if ext == 'wav' and u == 0
                        else f'Đang đọc giọng câu {done + 1}-{done + len(idxs)}/{len(segs)}...'))
            if not (os.path.exists(mp3) and os.path.getsize(mp3) > 500):
                tts(text, mp3, voice, rate, pitch,
                    on_wait=lambda a, u=u: status(j, msg=f'Edge TTS đang giới hạn lượt gọi, chờ thử lại (lần {a + 1})... Mẹo: hủy rồi chọn giọng VieNeu sẽ nhanh hơn.'),
                    cancel=lambda: check(j))
            d0 = dur(mp3); sp = min(max(d0 / slot, 1.0), maxspeed)
            wv = os.path.join(tdir, 'seg.wav')
            subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', mp3, '-af', f'atempo={sp:.3f}', '-ac', '1', '-ar', str(SR), '-sample_fmt', 's16', wv], check=True)
            with wave.open(wv) as f: pcm = array.array('h', f.readframes(f.getnframes()))
            off = int(start * SR); n = min(len(pcm), len(buf) - off)
            if n > 0: buf[off:off + n] = pcm[:n]
            spoken = d0 / sp
            spans.append((start, start + spoken))
            # subtitles: each line shown while ITS part of the sentence is being spoken (split by text length)
            uend = min(nxt - 0.05, start + max(last['end'] - start, spoken))
            lens = [max(1, len(segs[k]['tgt'])) for k in idxs]; tot = sum(lens); x = start; sx = start
            for k, L in zip(idxs, lens):
                y = uend if k == idxs[-1] else x + (uend - start) * L / tot
                sy = start + spoken * (sum(lens[:idxs.index(k) + 1]) / tot)
                items.append((x, max(y, x + 0.4), segs[k]['tgt'], sx, sy)); x = y; sx = sy
            done += len(idxs)
        vw = os.path.join(d, 'voice.wav')
        with wave.open(vw, 'wb') as f:
            f.setnchannels(1); f.setsampwidth(2); f.setframerate(SR); f.writeframes(buf.tobytes())
    else:
        for i, s in enumerate(segs):
            nxt = segs[i + 1]['start'] if i + 1 < len(segs) else total
            items.append((s['start'], min(nxt - 0.05, max(s['end'], s['start'] + 1)), s['tgt'], s['start'], s['end']))
    # subtitle files
    open(os.path.join(d, 'output.srt'), 'w', encoding='utf-8').write(
        '\n'.join(f'{k + 1}\n{srt_time(a)} --> {srt_time(b)}\n{t}\n' for k, (a, b, t, *_r) in enumerate(items)))
    maxc = int(opt.get('style', {}).get('maxChars', 42)) * int(opt.get('style', {}).get('maxLines', 2))
    items = stabilize(split_items(stabilize(items), maxc), min_dur=0.9)
    items = [(a, min(b_, total), *r) for a, b_, *r in items if a < total]
    burn = opt.get('burn', True)
    if voice_ocr: items = []; burn = False  # text is already on screen (auto boxes)
    ovs, use_ocr = ovs_for_render(get_ovs(j), opt, w0, h0, meta(j))
    if use_ocr:  # on-screen subs already translated in place -> skip whisper subs at the same moments (no double subs)
        dia = [(float(o['start']), float(o['end'])) for o in ovs if o.get('auto') and o.get('kind') == 'dialogue']
        items = [it for it in items if not any(min(it[1], b_) - max(it[0], a_) > 0.3 * (it[1] - it[0]) for a_, b_ in dia)]
        burn = burn and bool(items)
    OW, OH = frame_dims(opt, w, h)
    if burn: build_ass(os.path.join(d, 'subs.ass'), items, opt.get('style', {}), OW, OH)
    status(j, progress=82, msg='Đang ghép video (bước cuối)...')
    bgv = float(opt.get('bgVolume', 15)) / 100; vv = float(opt.get('voiceVolume', 100)) / 100
    cmd = ['ffmpeg', '-v', 'error', '-y', '-i', 'input.mp4']
    mus = next((f for f in os.listdir(d) if f.startswith('music.')), None)
    mo = opt.get('music') or {}
    use_music = bool(mus) and mo.get('on')
    has_a = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'a', '-show_entries', 'stream=index', '-of', 'csv=p=0',
                            os.path.join(d, 'input.mp4')], capture_output=True, text=True).stdout.strip() != ''
    rm = opt.get('removeMusic') or {}
    src_a = '0:a'; n0 = 1
    nv = bool(opt.get('removeVoice'))
    if has_a and (rm.get('on') or nv) and bgv > 0:
        kd = float(rm.get('drums', 60)) / 100; ko = float(rm.get('other', 35)) / 100
        cw = os.path.join(d, 'music_only.wav' if nv else f'clean_{int(kd*100)}_{int(ko*100)}.wav')
        if not os.path.exists(cw):
            import separate
            status(j, progress=81, msg='Đang chuẩn bị model tách nhạc (lần đầu tải ~80MB, có thể mất vài phút)...')
            separate.separate(os.path.join(d, 'input.mp4'), cw + '.tmp.wav', kd, ko,
                              progress=lambda f: status(j, msg=(f'Đang tách bỏ giọng gốc... {int(f * 100)}%' if nv else f'Đang tách bỏ nhạc gốc... {int(f * 100)}%')),
                              cancel=lambda: check(j), no_voice=nv)
            os.replace(cw + '.tmp.wav', cw)
        cmd += ['-i', os.path.basename(cw)]; src_a = '1:a'; n0 = 2
    if dub or use_music or src_a != '0:a':
        parts, mixin, n = [], [], n0
        if has_a and bgv > 0: parts.append(f'[{src_a}]volume={bgv}[bg]'); mixin.append('[bg]')
        if dub:
            cmd += ['-i', 'voice.wav']; vi = n; n += 1
            parts.append(f'[{vi}:a]volume={vv}[vo]')
            mixin.append('[vo]')
        if use_music:
            cmd += ['-stream_loop', '-1', '-i', mus]; mi = n; n += 1
            mv = float(mo.get('volume', 25)) / 100
            # gain envelope: duck to 30% while the voice speaks (0.25 s ramps), fade out over the last 3 s
            dk = '1'
            if dub and mo.get('duck', True) and spans:
                merged = []
                for a_, b_ in sorted(spans):
                    if merged and a_ - merged[-1][1] < 0.6: merged[-1][1] = max(merged[-1][1], b_)
                    else: merged.append([a_, b_])
                ins = '+'.join(f'clip(min((t-{a_ - .25:.2f})/0.25,({b_ + .25:.2f}-t)/0.25),0,1)' for a_, b_ in merged[:300])
                dk = f'(1-0.7*min(1,{ins}))'
            fo = f'clip(({total:.2f}-t)/3,0,1)'
            with open(os.path.join(d, 'music_gain.txt'), 'w') as gf: gf.write(f"volume='{mv}*{dk}*{fo}':eval=frame")
            parts.append(f'[{mi}:a]aresample=44100,asetpts=N/SR/TB,volume=volume=\'{mv}*{dk}*{fo}\':eval=frame[mu]')
            mixin.append('[mu]')
        parts.append(''.join(mixin) + f'amix=inputs={len(mixin)}:normalize=0:duration=first[aout]')
        cmd += ['-filter_complex', ';'.join(parts), '-map', '0:v', '-map', '[aout]', '-t', f'{total:.3f}']
    else:
        cmd += ['-map', '0:v', '-map', '0:a?']
    has_ov = build_overlay_ass(os.path.join(d, 'overlays.ass'), ovs, w0, h0)
    vf = blur_vf(opt, h0) + ov_blur_vf() + ('ass=overlays.ass,' if has_ov else '') + crop_vf(opt, w0, h0) + reframe_vf(opt, w, h) + ('ass=subs.ass' if burn else '')
    vf = vf.rstrip(',')
    if vf: cmd += ['-vf', vf, '-c:v', 'libx264', '-crf', '21', '-preset', 'fast']
    else: cmd += ['-c:v', 'copy']
    out = 'output.mp4'
    cmd += ['-c:a', 'aac', '-b:a', '160k', '-movflags', '+faststart', out]
    p = subprocess.Popen(cmd + ['-progress', 'pipe:1', '-nostats'], cwd=d, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    for line in p.stdout:
        if STATE.get(j, {}).get('cancel'):
            p.kill(); p.wait(); raise Cancelled()
        if line.startswith('out_time_us='):
            try: status(j, progress=82 + int(int(line.split('=')[1]) / 1e6 / total * 17))
            except ValueError: pass
    err = p.stderr.read()
    if p.wait() != 0: raise RuntimeError('ffmpeg lỗi: ' + err[-400:])
    meta(j, rendered=time.time())
    status(j, step='done', progress=100, msg='Xong! Video đã sẵn sàng.')

# ---------------- routes ----------------
@app.get('/')
def index():
    r = send_from_directory(app.static_folder, 'index.html', max_age=0)
    r.headers['Cache-Control'] = 'no-store'; return r

@app.get('/api/config')
def get_config():
    c = load_cfg(); k = c.get('key', '')
    return jsonify({**{x: y for x, y in c.items() if x != 'key'}, 'hasKey': bool(k), 'keyHint': (k[:4] + '…' + k[-4:]) if k else ''})

@app.post('/api/config')
def set_config():
    d = request.json or {}
    if 'key' in d and not d['key']: d.pop('key')
    save_cfg(d); return get_config()

@app.post('/api/models')
def models():
    k = (request.json or {}).get('key') or load_cfg().get('key')
    if not k: return jsonify({'error': 'Chưa nhập key'}), 400
    try: return jsonify({'models': gemini_models(k)})
    except Exception as e: return jsonify({'error': str(e)[:300]}), 400

VOICES = []
@app.get('/api/voices')
def voices():
    global VOICES
    if not VOICES:
        import edge_tts
        VOICES = sorted(asyncio.run(edge_tts.list_voices()), key=lambda v: v['ShortName'])
    out = []
    if VIENEU.available():
        try:
            for label, vid in VIENEU.list():
                g = 'Female' if '— Nữ' in label else 'Male'
                out.append({'id': 'vieneu:' + vid, 'locale': 'vi-VN (VieNeu)', 'gender': g, 'name': label, 'engine': 'vieneu'})
        except Exception as e:
            print('VieNeu unavailable:', e)
    out += [{'id': v['ShortName'], 'locale': v['Locale'], 'gender': v['Gender'], 'engine': 'edge',
             'name': v.get('FriendlyName', v['ShortName'])} for v in VOICES]
    return jsonify(out)

@app.post('/api/voice-sample')
def voice_sample():
    d = request.json or {}
    vce = d.get('voice', '')
    out = os.path.join(JOBS, f"sample_{uuid.uuid4().hex[:8]}.{'wav' if vce.startswith('vieneu:') else 'mp3'}")
    try: tts(d.get('text') or 'Xin chào, đây là giọng đọc thử.', out, d.get('voice', 'vi-VN-NamMinhNeural'),
        f"{int(d.get('rate', 0)):+d}%", f"{int(d.get('pitch', 0)):+d}Hz")
    except Exception as e: return jsonify({'error': str(e)[:300]}), 500
    resp = send_file(out, mimetype='audio/wav' if out.endswith('.wav') else 'audio/mpeg')
    threading.Timer(30, lambda: os.path.exists(out) and os.remove(out)).start()
    return resp

@app.get('/api/jobs')
def jobs():
    out = []
    for j in sorted(os.listdir(JOBS), key=lambda x: -os.path.getmtime(os.path.join(JOBS, x))):
        if os.path.isdir(os.path.join(JOBS, j)) and re.fullmatch(r'[a-f0-9]{12}', j):
            m = meta(j); out.append({'id': j, 'name': m.get('name'), 'created': m.get('created'), 'done': bool(m.get('rendered'))})
    return jsonify(out)

@app.post('/api/upload')
def upload():
    f = request.files.get('file')
    if not f: return jsonify({'error': 'Không có file'}), 400
    j = uuid.uuid4().hex[:12]; d = os.path.join(JOBS, j); os.makedirs(d)
    raw = os.path.join(d, 'raw' + os.path.splitext(f.filename)[1].lower()); f.save(raw)
    # normalise to mp4 (copy if possible)
    r = subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', raw, '-c', 'copy', '-movflags', '+faststart', os.path.join(d, 'input.mp4')])
    if r.returncode != 0:
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', raw, '-c:v', 'libx264', '-crf', '20', '-c:a', 'aac', os.path.join(d, 'input.mp4')], check=True)
    os.remove(raw)
    total, w, h = probe(os.path.join(d, 'input.mp4'))
    meta(j, name=f.filename, created=time.time(), duration=total, width=w, height=h)
    run_bg(j, do_transcribe, request.form.get('model', 'small'), request.form.get('lang') or None)
    return jsonify({'id': j})

@app.get('/api/job/<j>')
def job(j):
    jdir(j); st = STATE.get(j) or {'step': 'idle', 'progress': 0, 'msg': '', 'error': None, 'busy': False}
    return jsonify({'id': j, 'meta': meta(j), 'status': st, 'segs': get_segs(j),
                    'hasOutput': os.path.exists(os.path.join(jdir(j), 'output.mp4'))})

@app.post('/api/job/<j>/retranscribe')
def retranscribe(j):
    jdir(j); d = request.json or {}
    ok = run_bg(j, do_transcribe, d.get('model', 'small'), d.get('lang') or None)
    return jsonify({'ok': ok})

@app.post('/api/job/<j>/segs')
def save_segs(j):
    jdir(j); s = (request.json or {}).get('segs')
    if not isinstance(s, list): return jsonify({'error': 'bad'}), 400
    put_segs(j, s); return jsonify({'ok': True})

@app.post('/api/job/<j>/translate')
def translate(j):
    jdir(j); d = request.json or {}; c = load_cfg()
    key = d.get('key') or c.get('key')
    if not key: return jsonify({'error': 'Chưa nhập Google API key'}), 400
    ok = run_bg(j, do_translate, key, d.get('provider', 'auto'), d.get('model') or c.get('model'),
                d.get('target', 'vi'), d.get('context', ''), d.get('onlyEmpty', False), d)
    return jsonify({'ok': ok})

@app.post('/api/job/<j>/music')
def upload_music(j):
    d = jdir(j); f = request.files.get('file')
    for x in os.listdir(d):
        if x.startswith('music.'): os.remove(os.path.join(d, x))
    if not f: return jsonify({'ok': True, 'name': None})
    ext = os.path.splitext(f.filename)[1].lower() or '.mp3'
    f.save(os.path.join(d, 'music' + ext)); meta(j, music=f.filename)
    return jsonify({'ok': True, 'name': f.filename})

@app.post('/api/job/<j>/fix-breaks')
def fix_breaks_route(j):
    jdir(j); s = get_segs(j); n = fix_breaks(s); put_segs(j, s)
    return jsonify({'ok': True, 'n': n})

@app.post('/api/job/<j>/describe')
def describe(j):
    d = jdir(j); q = request.json or {}; c = load_cfg()
    key = q.get('key') or c.get('key')
    if not key: return jsonify({'error': 'Chua nhap Google API key'}), 400
    segs = get_segs(j); lines = [(x.get('tgt') or x.get('src') or '').strip() for x in segs]
    try: ovs = json.load(open(os.path.join(d, 'overlays.json'), encoding='utf-8'))
    except Exception: ovs = []
    seen = []
    for o in ovs:
        t = (o.get('text') or '').strip()
        if t and t not in seen: seen.append(t)
    body = '\n'.join(l for l in lines if l)[:12000]; onscreen = '\n'.join(seen)[:4000]
    if not (body or onscreen): return jsonify({'error': 'Chua co phu de / chu tren hinh de tom tat'}), 400
    lang = q.get('target', 'vi')
    prompt = ("You write social-video metadata (TikTok / YouTube Shorts / Facebook Reels). Language: " + lang + ".\n"
              "From the subtitles and on-screen text of a video below, return JSON {\"title\": str, \"description\": str, \"hashtags\": [str]}.\n"
              "- title: catchy but honest, max 90 characters, no clickbait lies, no emoji spam (max 1 emoji).\n"
              "- description: 3-6 short lines: what the video shows, key steps/ingredients or points, a soft call to follow/save. If it is a recipe, list ingredients with amounts.\n"
              "- hashtags: 5-8 relevant tags without spaces, starting with #.\n"
              "- Do NOT mention translation, dubbing, AI or the original language/platform.\n\n"
              "SUBTITLES:\n" + body + "\n\nON-SCREEN TEXT:\n" + onscreen)
    try:
        r = gem_call(key, q.get('model') or c.get('model'), prompt, want_json=True, temperature=0.7)
        if isinstance(r, str): r = json.loads(r)
        if isinstance(r, list): r = r[0]
    except Exception as e:
        return jsonify({'error': f'Gemini loi: {e}'}), 500
    out = {'title': str(r.get('title', '')).strip(), 'description': str(r.get('description', '')).strip(),
           'hashtags': [str(h).strip() for h in (r.get('hashtags') or []) if str(h).strip()]}
    meta(j, describe=out)
    with open(os.path.join(d, 'output_info.txt'), 'w', encoding='utf-8') as f:
        f.write(out['title'] + '\n\n' + out['description'] + '\n\n' + ' '.join(out['hashtags']) + '\n')
    return jsonify(out)

@app.post('/api/job/<j>/translate-one')
def translate_one_route(j):
    jdir(j); d = request.json or {}; c = load_cfg()
    key = d.get('key') or c.get('key')
    if not key: return jsonify({'error': 'Chưa nhập Google API key'}), 400
    try:
        r = translate_one(j, key, d.get('model') or c.get('model'), d.get('target', 'vi'), int(d['i']), d.get('hint', ''), d)
        return jsonify({'ok': True, 'tgt': r})
    except Exception as e:
        return jsonify({'error': explain_key_error('Gemini', e)}), 400

@app.post('/api/job/<j>/render')
def render(j):
    jdir(j); ok = run_bg(j, do_render, request.json or {}); return jsonify({'ok': ok})

@app.get('/api/version')
def version():
    import update
    try: latest = update.latest_version()
    except Exception as e: latest = None
    return jsonify({'current': VERSION, 'latest': latest, 'canUpdate': bool(latest) and latest != VERSION and VERSION != 'dev'})

@app.post('/api/update')
def do_update():
    import update
    if any(s.get('busy') for s in STATE.values()):
        return jsonify({'error': 'Đang có tác vụ chạy, hủy hoặc chờ xong rồi cập nhật'}), 400
    try: msg = update.apply()
    except Exception as e: return jsonify({'error': str(e)[:300]}), 500
    def restart():
        time.sleep(1.5)
        os.environ['VIDUB_NO_BROWSER'] = '1'  # the open page reloads itself
        subprocess.Popen(['wscript', os.path.join(ROOT, 'ViDub.vbs')], cwd=ROOT)
        os._exit(0)
    threading.Thread(target=restart, daemon=True).start()
    return jsonify({'ok': True, 'msg': msg})

@app.post('/api/shutdown')
def shutdown():
    for j, s in STATE.items():
        if s.get('busy'): s['cancel'] = True
    def bye():
        time.sleep(0.8)
        try: VIENEU.p and VIENEU.p.kill()
        except Exception: pass
        os._exit(0)
    threading.Thread(target=bye, daemon=True).start()
    return jsonify({'ok': True})

@app.get('/api/job/<j>/overlays')
def overlays_get(j):
    jdir(j); return jsonify(get_ovs(j))

@app.post('/api/job/<j>/overlays')
def overlays_put(j):
    jdir(j); ovs = (request.json or {}).get('overlays') or []
    json.dump(ovs, open(ov_path(j), 'w', encoding='utf-8'), ensure_ascii=False, indent=0)
    return jsonify({'ok': True, 'n': len(ovs)})

@app.post('/api/job/<j>/ocr')
def ocr_route(j):
    jdir(j); d = request.json or {}; c = load_cfg()
    key = d.get('key') or c.get('key')
    if not key: return jsonify({'error': 'Chưa nhập Google API key (Gemini) — cần để đọc + dịch chữ trên hình'}), 400
    ok = run_bg(j, do_ocr, key, d.get('model') or c.get('model') or 'gemini-2.5-flash', d.get('target', 'vi'), d)
    return jsonify({'ok': ok})

@app.post('/api/job/<j>/ocr-box')
def ocr_box(j):
    """User drew a box on the video: OCR that area, find how long the text stays, translate, return one overlay."""
    import cv2, difflib
    d = request.json or {}; c = load_cfg(); key = d.get('key') or c.get('key')
    if not key: return jsonify({'error': 'Chưa nhập Google API key (Gemini)'}), 400
    t = float(d.get('time', 0)); bx, by, bw, bh = (float(d[k]) for k in ('x', 'y', 'w', 'h'))
    cap = cv2.VideoCapture(os.path.join(jdir(j), 'input.mp4'))
    total = cap.get(cv2.CAP_PROP_FRAME_COUNT) / max(1, cap.get(cv2.CAP_PROP_FPS))
    eng = ocr_engine()
    def read(tt):
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0, tt) * 1000); ok, f = cap.read()
        if not ok: return '', None, None
        H, W = f.shape[:2]; X, Y = int(bx * W), int(by * H); cw, ch = max(8, int(bw * W)), max(8, int(bh * H))
        r, _ = eng(f[Y:Y + ch, X:X + cw])
        r = [x for x in (r or []) if float(x[2]) > 0.4]
        if not r: return '', None, (W, H)
        xs = [p[0] for x in r for p in x[0]]; ys = [p[1] for x in r for p in x[0]]
        r.sort(key=lambda x: (round(x[0][0][1] / max(8, ch * .25)), x[0][0][0]))
        return ' '.join(x[1] for x in r), (X + min(xs), Y + min(ys), X + max(xs), Y + max(ys)), (W, H)
    txt, box, wh = read(t)
    if not txt: return jsonify({'error': 'Không đọc được chữ trong vùng này. Kéo khung rộng hơn, ôm trọn dòng chữ.'}), 400
    same = lambda a: a and difflib.SequenceMatcher(None, a, txt).ratio() > 0.6
    t0 = t
    while t0 - 0.5 >= 0 and t - t0 < 15 and same(read(t0 - 0.5)[0]): t0 -= 0.5
    t1 = t
    while t1 + 0.5 < total and t1 - t < 15 and same(read(t1 + 0.5)[0]): t1 += 0.5
    cap.release()
    m = meta(j); tl = LANG_NAMES.get(d.get('target', 'vi'), d.get('target', 'vi'))
    res = gem_call(key, d.get('model') or c.get('model'),
                   f"This is a subtitle line read by OCR from a video frame (may contain OCR mistakes). Context: {m.get('notes') or ''}\n"
                   f"Fix the source text if obviously misread, then translate it into {tl}, short spoken subtitle style.\n"
                   f"OCR text: {txt}\nReturn ONLY JSON: {{\"src\": \"...\", \"tgt\": \"...\"}}", True, 0.2)
    if isinstance(res, list): res = res[0] if res else {}
    tgt = (res.get('tgt') or '').strip() if isinstance(res, dict) else ''
    if not tgt: return jsonify({'error': 'Gemini không trả bản dịch, thử lại.'}), 400
    W, H = wh; x1, y1, x2, y2 = box; ow, oh = (x2 - x1) / W, (y2 - y1) / H
    nw = min(0.96, max(ow * 1.15, len(tgt) * oh * 0.5)); cx = (x1 + x2) / 2 / W
    nx = min(max(0.0, cx - nw / 2), 1 - nw); pv = oh * 0.15
    ref = next((o for o in get_ovs(j) if o.get('auto') and o.get('kind') == 'dialogue'), {})
    ov = {'align': 'center', 'auto': True, 'bg': '#000000', 'bgOpacity': 1, 'color': '#ffffff', 'scale': 1, 'fit': 'text',
          **{k: ref[k] for k in ('bg', 'bgOpacity', 'color', 'font', 'mode', 'pad', 'radius', 'bord', 'bordW') if k in ref},
          'kind': 'dialogue', 'src': (res.get('src') or txt).strip(), 'text': tgt,
          'start': round(max(0, t0 - 0.3), 2), 'end': round(min(total, t1 + 0.5), 2),
          'x': round(nx, 4), 'y': round(max(0, y1 / H - pv), 4), 'w': round(nw, 4), 'h': round(oh + 2 * pv, 4),
          'ox': round(x1 / W, 4), 'oy': round(y1 / H, 4), 'ow': round(ow, 4), 'oh': round(oh, 4), 'lh': round(oh, 4)}
    return jsonify({'overlay': ov})

@app.post('/api/job/<j>/thumb')
def api_thumb(j):
    """Thumbnail: one frame + big title text (fill, thick outline, soft glow)."""
    d = jdir(j); b = request.get_json(force=True) or {}
    src = os.path.join(d, 'input.mp4')
    w, h = map(int, subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                                              'stream=width,height', '-of', 'csv=p=0', src], text=True).strip().split(',')[:2])
    txt = (b.get('text') or '').replace('{', '(').replace('}', ')').replace('\\', '/').strip()
    lines = [l.strip() for l in txt.split('\n') if l.strip()] or ['']
    fs = h * float(b.get('size', 8)) / 100
    fs = min(fs, w * .92 / (max(len(l) for l in lines) * .58 + .01))
    y = h * float(b.get('y', 70)) / 100
    fn = re.sub(r'[{}\\,]', '', b.get('font') or 'Arial Black')
    c1 = ass_color(b.get('color', '#FFE14D'), 1.0)[4:]; c2 = ass_color(b.get('color2') or b.get('color', '#FFE14D'), 1.0)[4:]
    oc = ass_color(b.get('outline', '#C8102E'), 1.0)[4:]; gc = ass_color(b.get('glow', '#FF7A00'), 1.0)[4:]
    bo = fs * float(b.get('bord', 10)) / 100
    body = r'\N'.join(lines)
    pos = f'\\an5\\pos({w / 2:.0f},{y:.0f})\\fn{fn}\\fs{fs:.0f}\\b1'
    ev = []
    if b.get('glowOn', True):
        ev.append(f'Dialogue: 0,0:00:00.00,9:00:00.00,T,,0,0,0,,{{{pos}\\1c&H{gc}&\\3c&H{gc}&\\bord{bo * 2.6:.1f}\\blur{fs * .35:.0f}\\shad0}}{body}')
    ev.append(f'Dialogue: 1,0:00:00.00,9:00:00.00,T,,0,0,0,,{{{pos}\\1c&H{c1}&\\3c&H{oc}&\\bord{bo:.1f}\\shad{fs * .05:.1f}\\4c&H000000&}}{body}')
    if c2 != c1:  # simple 2-tone: lower half in colour 2
        ev.append(f'Dialogue: 2,0:00:00.00,9:00:00.00,T,,0,0,0,,{{{pos}\\1c&H{c2}&\\bord0\\shad0\\clip(0,{y:.0f},{w},{h})}}{body}')
    if b.get('frame'):
        fc = ass_color(b.get('frameColor', '#FFB000'), 1.0)[4:]; t = max(4, w * .012)
        ev.append(f'Dialogue: 3,0:00:00.00,9:00:00.00,T,,0,0,0,,{{\\an7\\pos(0,0)\\1a&HFF&\\3c&H{fc}&\\bord{t:.0f}\\blur{t/2:.0f}\\shad0\\p1}}m {t} {t} l {w-t} {t} {w-t} {h-t} {t} {h-t}{{\\p0}}')
    hdr = (f"[Script Info]\nScriptType: v4.00+\nPlayResX: {w}\nPlayResY: {h}\nWrapStyle: 2\nScaledBorderAndShadow: yes\n\n"
           "[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
           f"Style: T,{fn},40,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,2,0,5,0,0,0,1\n\n"
           "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n")
    open(os.path.join(d, 'thumb.ass'), 'w', encoding='utf-8-sig').write(hdr + '\n'.join(ev) + '\n')
    out = os.path.join(d, 'thumbnail.jpg')
    r = subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', str(float(b.get('time', 0))), '-i', 'input.mp4', '-frames:v', '1',
                        '-vf', 'ass=thumb.ass', '-q:v', '2', 'thumbnail.jpg'], cwd=d, capture_output=True, text=True)
    if r.returncode or not os.path.exists(out): return jsonify(error=r.stderr[-300:] or 'Không tạo được ảnh'), 500
    return send_file(out, mimetype='image/jpeg', max_age=0)

@app.post('/api/job/<j>/ocr-clear')
def ocr_clear(j):
    jdir(j); ovs = [o for o in get_ovs(j) if not o.get('auto')]
    json.dump(ovs, open(ov_path(j), 'w', encoding='utf-8'), ensure_ascii=False, indent=0)
    meta(j, ocr={}); return jsonify({'ok': True, 'n': len(ovs)})

@app.post('/api/job/<j>/cancel')
def cancel(j):
    jdir(j)
    if not STATE.get(j, {}).get('busy'): return jsonify({'ok': False, 'msg': 'Không có tác vụ nào đang chạy'})
    STATE[j]['cancel'] = True; status(j, msg='Đang hủy...')
    return jsonify({'ok': True})

@app.post('/api/job/<j>/preview')
def preview(j):
    d = jdir(j); body = request.json or {}; m = meta(j)
    t = float(body.get('time', 1)); text = body.get('text') or 'Phụ đề xem thử — Preview subtitle'
    ass = os.path.join(d, 'preview.ass')
    st = body.get('style', {})
    first = split_sub(text, int(st.get('maxChars', 42)) * int(st.get('maxLines', 2)))[0]
    _bx = crop_box(body, m['width'], m['height']); cw_, ch_ = (_bx[2], _bx[3]) if _bx else (m['width'], m['height'])
    OW, OH = frame_dims(body, cw_, ch_)
    build_ass(ass, [(0, 100, first, -2.0, 2.0)], st, OW, OH)
    ovs = body.get('overlays'); ovs = get_ovs(j) if ovs is None else ovs
    ovs, use_ocr = ovs_for_render(ovs, body, m['width'], m['height'], m)
    if use_ocr and any(o.get('auto') and o.get('kind') == 'dialogue' and float(o['start']) <= t < float(o['end']) for o in ovs):
        build_ass(ass, [], st, OW, OH)  # OCR subtitle shown here -> no extra whisper sub (same as final render)
    has_ov = build_overlay_ass(os.path.join(d, 'preview_ov.ass'), ovs, m['width'], m['height'], t0=t)
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', str(t), '-i', 'input.mp4', '-frames:v', '1', '-vf',
                    'setpts=PTS-STARTPTS,' + blur_vf(body, m['height']) + ov_blur_vf() + ('ass=preview_ov.ass,' if has_ov else '') + crop_vf(body, m['width'], m['height']) + reframe_vf(body, cw_, ch_) + 'ass=preview.ass', 'preview.jpg'], cwd=d, check=True)
    return send_file(os.path.join(d, 'preview.jpg'), mimetype='image/jpeg', max_age=0)

@app.get('/api/job/<j>/file/<name>')
def jfile(j, name):
    if name not in ('input.mp4', 'output.mp4', 'output.srt'): abort(404)
    p = os.path.join(jdir(j), name)
    if not os.path.exists(p): abort(404)
    base = os.path.splitext(meta(j).get('name') or 'video')[0]
    dl = request.args.get('dl')
    return send_file(p, conditional=True, as_attachment=bool(dl),
                     download_name=f"{base}_vi{os.path.splitext(name)[1]}" if dl else None)

@app.delete('/api/job/<j>')
def delete(j):
    shutil.rmtree(jdir(j), ignore_errors=True); STATE.pop(j, None); return jsonify({'ok': True})

if __name__ == '__main__':
    import webbrowser, socket
    if sys.stdout is None or 'pythonw' in os.path.basename(sys.executable).lower():
        log = open(os.path.join(ROOT, 'vidub.log'), 'a', encoding='utf-8', buffering=1)
        sys.stdout = sys.stderr = log
    s = socket.socket()
    try: s.bind(('127.0.0.1', 7860)); s.close()
    except OSError:  # already running -> just open the page
        webbrowser.open('http://localhost:7860'); sys.exit(0)
    if not os.environ.get('VIDUB_NO_BROWSER'):
        threading.Timer(1.5, lambda: webbrowser.open('http://localhost:7860')).start()
    print(time.strftime('%Y-%m-%d %H:%M:%S'), 'ViDub', VERSION, 'started')
    app.run(host='127.0.0.1', port=7860, threaded=True)
