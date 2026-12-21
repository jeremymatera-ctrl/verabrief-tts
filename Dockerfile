FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
      espeak-ng ffmpeg && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Bake the model and voices into the image so a run never depends on
# HuggingFace being reachable. ~330MB, downloaded once at build.
RUN python -c "\
from kokoro import KPipeline; \
p = KPipeline(lang_code='a'); \
[p.load_voice(v) for v in ['af_heart', 'am_michael']]; \
print('model and voices baked')"

COPY render.py .
CMD ["python", "render.py"]
