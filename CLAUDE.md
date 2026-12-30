# VERABRIEF TTS

Python, Railway service `verabrief-tts`, hourly cron. Separate repo from the API.

Finds briefs where `audio IS NULL AND content IS NOT NULL`, synthesizes `content.audio_script`, writes back `audio`, `audio_seconds`, `audio_voice`, `audio_generated_at`.

Synthesis is **local and CPU-bound**: roughly 285 seconds for a seven-minute episode. Two pending briefs in one pass take about ten minutes. This is the cost that scales badly with subscribers, not the API tokens.

## Pronunciation

`LEXICON` in `render.py` rewrites text immediately before synthesis. Published scripts keep the real spelling; only the spoken form changes.

Longest forms first - `verabrief.com` must be replaced before the bare `verabrief`.

Add words the voice fumbles here rather than changing engines.
