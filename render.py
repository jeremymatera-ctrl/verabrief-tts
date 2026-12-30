# --- TORCHSCRIPT SHIM (must precede any kokoro/spacy import) ---
# spacy-curated-transformers decorates functions with @torch.jit.script at import
# time, and spaCy imports it via entry points when KPipeline builds its G2P stack.
# Newer torch builds don't expose torch.jit.script, which kills every render.
# We never use curated-transformers, so pass-through stand-ins are safe.
import torch
torch.set_num_threads(2)
import torch.jit as _tjit
print("torch", torch.__version__, flush=True)
for _n in ("script", "script_method", "export", "unused", "ignore"):
    if not hasattr(_tjit, _n):
        setattr(_tjit, _n, lambda f=None, *a, **k: f)
del _tjit
# --- END SHIM ---

import os, sys, io, time, json, subprocess
import json
import numpy as np, soundfile as sf, psycopg
from kokoro import KPipeline

VOICE = os.environ.get("TTS_VOICE", "af_heart")
SAMPLE_RATE = 24000
LOOKBACK_DAYS = int(os.environ.get("TTS_LOOKBACK_DAYS", "3"))

_pipeline = None


def get_pipeline():
    global _pipeline
    if _pipeline is None:
        _pipeline = KPipeline(lang_code="a")
    return _pipeline


GAP_SECONDS = 0.4
_bookends = None


def _speech_rms(a):
    """RMS over the loud part only, so leading silence does not drag it down."""
    m = np.abs(a)
    peak = m.max()
    if peak <= 0:
        return 1e-6
    loud = m[m > peak * 0.05]
    return float(np.sqrt((loud ** 2).mean())) if loud.size else 1e-6


def _match_level(clip, target_rms):
    """Scale a recording to sit at the same loudness as the synthesized voice."""
    scaled = clip * (target_rms / _speech_rms(clip))
    peak = float(np.max(np.abs(scaled)))
    if peak > 0.97:
        scaled = scaled * (0.97 / peak)
    return scaled.astype(np.float32)


def get_bookends():
    """Jeremy's recorded intro and outro. Absent files are not an error -
    the episode just ships without them."""
    global _bookends
    if _bookends is None:
        here = os.path.dirname(os.path.abspath(__file__))

        def load(name):
            path = os.path.join(here, name)
            if not os.path.exists(path):
                print(f"no {name}, skipping bookend", flush=True)
                return None
            a, sr = sf.read(path, dtype="float32")
            if a.ndim > 1:
                a = a.mean(axis=1)
            if sr != SAMPLE_RATE:
                print(f"WARNING: {name} is {sr} Hz, expected {SAMPLE_RATE} - skipping", flush=True)
                return None
            return a

        _bookends = (load("intro.wav"), load("outro.wav"))
    return _bookends


# The voice reads VERABRIEF as an unknown token and mangles it. Spell it the way
# it sounds, for the voice only - the published script keeps the real spelling.
# Longest forms first: the domain has to be caught before the bare word is.
LEXICON = [
    ("verabrief.com", "Vera Brief dot com"),
    ("VERABRIEF",     "Vera Brief"),
    ("VeraBrief",     "Vera Brief"),
    ("Verabrief",     "Vera Brief"),
    ("verabrief",     "Vera Brief"),
]

def apply_lexicon(text):
    for written, spoken in LEXICON:
        text = text.replace(written, spoken)
    return text

def synthesize(text, voice=VOICE):
    text = apply_lexicon(text)
    chunks = [audio for _, _, audio in get_pipeline()(text, voice=voice)]
    if not chunks:
        raise RuntimeError("kokoro produced no audio")
    full = np.asarray(np.concatenate(chunks), dtype=np.float32)

    intro, outro = get_bookends()
    if intro is not None or outro is not None:
        target = _speech_rms(full)
        gap = np.zeros(int(SAMPLE_RATE * GAP_SECONDS), dtype=np.float32)
        parts = []
        if intro is not None:
            parts += [_match_level(intro, target), gap]
        parts.append(full)
        if outro is not None:
            parts += [gap, _match_level(outro, target)]
        full = np.concatenate(parts)

    wav = io.BytesIO()
    sf.write(wav, full, SAMPLE_RATE, format="WAV")
    wav.seek(0)

    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error",
         "-f", "wav", "-i", "pipe:0",
         "-codec:a", "libmp3lame", "-b:a", "96k", "-ac", "1",
         "-f", "mp3", "pipe:1"],
        input=wav.read(), capture_output=True, check=True)

    return proc.stdout, len(full) / SAMPLE_RATE


PENDING = """
    SELECT id, content
    FROM briefs
    WHERE audio IS NULL
      AND date >= CURRENT_DATE - %s
      AND content IS NOT NULL
    ORDER BY date DESC
"""


def main():
    dsn = os.environ.get("DATABASE_URL")
    if not dsn:
        sys.exit("DATABASE_URL not set")

    stats = {"considered": 0, "rendered": 0, "skipped": 0, "errors": 0}
    t_start = time.time()

    with psycopg.connect(dsn) as conn:
        rows = conn.execute(PENDING, (LOOKBACK_DAYS,)).fetchall()
        print(f"{len(rows)} brief(s) without audio in the last {LOOKBACK_DAYS} days")

        for brief_id, content in rows:
            stats["considered"] += 1
            try:
                script = (json.loads(content) or {}).get("audio_script")
            except Exception:
                script = None

            if not script or not script.strip():
                print(f"  brief {brief_id}: no audio_script, skipping")
                stats["skipped"] += 1
                continue

            try:
                t0 = time.time()
                mp3, secs = synthesize(script)
                conn.execute(
                    """UPDATE briefs
                       SET audio = %s, audio_seconds = %s,
                           audio_voice = %s, audio_generated_at = NOW()
                       WHERE id = %s""",
                    (mp3, int(secs), VOICE, brief_id))
                conn.commit()
                print(f"  brief {brief_id}: {secs:.0f}s audio, "
                      f"{len(mp3)/1024:.0f}KB, {time.time()-t0:.0f}s render")
                stats["rendered"] += 1
            except Exception as e:
                print(f"  brief {brief_id}: FAILED {type(e).__name__}: {e}")
                stats["errors"] += 1

    duration_ms = int((time.time() - t_start) * 1000)
    ok = stats["errors"] == 0

    try:
        with psycopg.connect(dsn) as jr:
            jr.execute(
                "INSERT INTO job_runs (job, stats, duration_ms, ok, created_at, updated_at) "
                "VALUES (%s, %s, %s, %s, NOW(), NOW())",
                ("render_audio", json.dumps(stats), duration_ms, ok))
            jr.commit()
        print("  job_run recorded", flush=True)
    except Exception as e:
        print(f"  job_run insert FAILED {type(e).__name__}: {e}", flush=True)

    print(f"done in {time.time()-t_start:.0f}s: {stats}", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
