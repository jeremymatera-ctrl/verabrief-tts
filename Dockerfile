FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
      espeak-ng ffmpeg && rm -rf /var/lib/apt/lists/*

# Torch spawns one thread per visible host core, but the container is
# throttled to far fewer, so the threads thrash instead of working.
# Measured: 2.0x realtime on the first build, under 0.25x now, 10.5x on
# a laptop. Cap them.
ENV OMP_NUM_THREADS=2
ENV MKL_NUM_THREADS=2

WORKDIR /app

# CPU-only torch FIRST. The default wheel drags in ~2.5GB of CUDA libraries
# that can never run here - no GPU in a Railway cron container.
# Pinned: torch 2.16 removed the TorchScript frontend (torch.jit.script et al).
# Kokoro's G2P stack still decorates with it, so an unpinned torch breaks
# every render the first time a rebuild picks up a newer wheel.
RUN pip install --no-cache-dir "torch<2.16" --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# spacy loads every registered plugin at startup, and this one breaks against
# current torch (@torch.jit.script no longer exists). Kokoro only needs spaCy
# for part-of-speech tagging, so remove it.
RUN pip uninstall -y spacy-curated-transformers curated-transformers

# Bake model and voices so a run never depends on HuggingFace being reachable.
RUN python -c "\
from kokoro import KPipeline; \
p = KPipeline(lang_code='a'); \
[p.load_voice(v) for v in ['af_heart', 'am_michael']]; \
print('model and voices baked')"

COPY intro.wav outro.wav ./
COPY render.py .
# -u: unbuffered stdout. Without it every print is held until the process
# exits, so a run in progress shows nothing and a hung run is undiagnosable.
CMD ["python", "-u", "render.py"]
