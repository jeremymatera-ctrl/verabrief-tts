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
import numpy as np, soundfile as sf, psycopg
from kokoro import KPipeline

VOICE = os.environ.get("TTS_VOICE", "am_michael")
SAMPLE_RATE = 24000
LOOKBACK_DAYS = int(os.environ.get("TTS_LOOKBACK_DAYS", "3"))

_pipeline = None


def get_pipeline():
    global _pipeline
    if _pipeline is None:
        _pipeline = KPipeline(lang_code="a")
    return _pipeline


def synthesize(text, voice=VOICE):
    chunks = [audio for _, _, audio in get_pipeline()(text, voice=voice)]
    if not chunks:
        raise RuntimeError("kokoro produced no audio")
    full = np.concatenate(chunks)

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

    print(f"done in {time.time()-t_start:.0f}s: {stats}")
    sys.exit(0)


if __name__ == "__main__":
    main()
