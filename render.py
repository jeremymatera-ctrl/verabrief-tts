import os, sys, time, io, subprocess
import numpy as np, soundfile as sf
from kokoro import KPipeline

VOICE = os.environ.get("TTS_VOICE", "am_michael")
SAMPLE_RATE = 24000


_pipeline = None


def get_pipeline():
    """Load once. Model init is a fixed ~20s cost, not per-render."""
    global _pipeline
    if _pipeline is None:
        _pipeline = KPipeline(lang_code="a")
    return _pipeline


def synthesize(text, voice=VOICE):
    """Text -> mp3 bytes. Returns (mp3_bytes, duration_seconds)."""
    pipeline = get_pipeline()
    chunks = [audio for _, _, audio in pipeline(text, voice=voice)]
    if not chunks:
        raise RuntimeError("kokoro produced no audio")
    full = np.concatenate(chunks)

    wav = io.BytesIO()
    sf.write(wav, full, SAMPLE_RATE, format="WAV")
    wav.seek(0)

    # 64kbps mono is plenty for speech and keeps a 3-minute brief near 1.4MB
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error",
         "-f", "wav", "-i", "pipe:0",
         "-codec:a", "libmp3lame", "-b:a", "64k", "-ac", "1",
         "-f", "mp3", "pipe:1"],
        input=wav.read(), capture_output=True, check=True)

    return proc.stdout, len(full) / SAMPLE_RATE


if __name__ == "__main__":
    # Stage 1: prove the container renders. Stage 2 adds the database.
    text = os.environ.get("TTS_TEST_TEXT") or open("sample.txt").read() if os.path.exists("sample.txt") else os.environ.get("TTS_TEST_TEXT") or (
        "This is VERABRIEF, checking that speech synthesis runs correctly "
        "inside the container. The Department of Justice confirmed a breach, "
        "though the artificial intelligence attribution rests on press "
        "characterization rather than published forensics.")

    t_load = time.time()
    get_pipeline()
    load_secs = time.time() - t_load

    t0 = time.time()
    mp3, secs = synthesize(text)
    elapsed = time.time() - t0

    print(f"load:     {load_secs:.1f}s (one time)")
    print(f"voice:    {VOICE}")
    print(f"audio:    {secs:.1f}s")
    print(f"render:   {elapsed:.1f}s  ({secs/elapsed:.1f}x realtime)")
    print(f"mp3:      {len(mp3)/1024:.0f} KB")
    sys.exit(0)
