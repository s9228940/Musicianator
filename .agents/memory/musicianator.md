---
name: Musicianator project
description: Flask+OpenAI RAG music theory tutor app; architecture, API design, and UI decisions.
---

# Musicianator — Key Decisions

## Stack
Flask (port 5000), OpenAI GPT-4o (chat+analyze+quiz), GPT-4o-mini (suggest+check), pdfplumber (text), pypdfium2 (vision rendering), numpy (cosine similarity).

## Background indexing
PDFs in project root are indexed in a daemon thread on startup. Embeddings cached in `embeddings_cache.json` (212 chunks). Cache key = file mtime + size — must delete cache if PDFs change.

## API Endpoints
- `/chat` — streaming GPT-4o with RAG context; accepts `sheet_id` for uploaded PDF context
- `/upload` — PDF upload, stores extracted text in `uploaded_sheets` dict, returns `sheet_id`
- `/analyze` — GPT-4o JSON mode; returns key, time_sig, tempo, difficulty, sections, composer, style, year
- `/suggest` — GPT-4o-mini; returns 4 piece-specific suggested questions
- `/quiz` — GPT-4o JSON mode; generates timed practice question for a topic+difficulty
- `/check` — GPT-4o-mini JSON mode; checks student answer leniently (enharmonics, paraphrases)
- `/status` — indexing progress + pdf_names list

## UI Architecture
Two main tabs: Chat and Practice.
- Chat: piano keyboard widget (2-octave C4-C6, chord highlighting), AI suggested questions strip, analysis sidebar panel, progress tracking (localStorage key `musicianator_v2`).
- Practice: setup screen (topic/difficulty/length) → session screen (timer, question card, answer input, hint, feedback) → results screen (score %, avg time, best time, review list).

## Background Effects (CSS+Canvas)
- `#bg-canvas`: JS canvas particle system (38 particles, blue tinted, float upward)
- `.bg-staff`: repeating-linear-gradient creating 5-line staff groups (opacity 0.032)
- `.glow-orbs`: 3 fixed radial-gradient divs with blur+animation (opacity 0.05-0.13)
- `.fn` (float-notes): unicode music symbols (♩♪♫♬𝄞𝄢) with floatNote keyframe animation

**Why:** User requested Spotify/Ableton/Notion aesthetic — keep all effects VERY subtle (<0.13 opacity) to maintain minimalist feel.

## Practice flow
`pr` object holds state: topic, difficulty, sessionLength, qIdx, score, times[], results[].
Flow: `startPractice()` → `loadQuestion()` → `submitAnswer()` → `nextQuestion()` → `showResults()` or loop.
Best scores saved per topic in localStorage `musicianator_v2.bestScores`.

## System prompt
GPT-4o is allowed general music knowledge fallback (not restricted to PDFs only). User explicitly requested this.
