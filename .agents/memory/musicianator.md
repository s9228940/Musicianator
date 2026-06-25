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
- `/analyze` — first does an OpenAI Responses-API web search (web_search_preview) for accurate composer/year/style, then a GPT-4o JSON call; returns key, time_sig, tempo, difficulty, sections, composer, style, year. Prompt forbids inventing tempo (null unless printed in score text). See [openai-web-search](openai-web-search.md).
- `/suggest` — GPT-4o-mini; returns 4 piece-specific suggested questions
- `/quiz` — GPT-4o JSON mode; generates timed practice question for a topic+difficulty
- `/check` — GPT-4o-mini JSON mode; checks student answer leniently (enharmonics, paraphrases)
- `/status` — indexing progress + pdf_names list

## UI Architecture
Two main tabs: Chat and Practice. Layout: left sidebar | main | right context panel.
- Sidebar: library search (filters `.lib-card` by `data-name`), upload zone, library cards with lazy real PDF thumbnails (img src=/pdf-page page=0, onerror falls back to CSS staff placeholder), pinned progress block at bottom (sidebar uses internal scroll on `.library-list`, NOT whole-sidebar scroll).
- Chat: dashboard home-state shown when `conversationHistory` empty (welcome card w/ score count, quick actions, suggested chips that fill input, recent activity) — `enterChatView()` swaps dashboard→messages on first message/piece select. Piano keyboard widget (3-octave C3–C6, clicking keys appends note names to chat input + green pk-played toggle, chord highlighting). Black keys show BOTH enharmonic spellings; a sharp/flat toggle (`toggleSpelling`, persisted `musicianator_spelling`) sets which is emitted via the key's `data-out` attr, while `data-name` stays canonical sharp so played-state (`playedNoteKeys`) and chord highlight (NOTE_PC) survive toggling. AI suggested-question strip (these auto-send). Progress in localStorage `musicianator_v2`.
- Theme: light/dark toggle (`toggleTheme`/`applyTheme`, persisted `musicianator_theme`, default dark). Implemented purely via CSS custom properties under `[data-theme="light"]`; an inline `<head>` script sets the attr before CSS loads to avoid a flash. All surfaces must use vars (incl. `--viewer-bg`, `--chrome-bg*` for topbar/tabs/input) — hardcoded dark colors stay dark in light mode. Decorative brand/avatar tiles intentionally stay dark navy.
- Right context panel: tabbed Insights | Score. Insights = analysis (key/time/tempo/difficulty grid + estimated chord-complexity meter + suggested concept chips + AI insight card). Score = the PDF page viewer (/pdf-page + /pdf-info nav). Opened via topbar Insights btn, library 👁, or auto on piece select.

## Design aesthetic
Refined Notion/Linear/Spotify/Ableton dark theme. Background is ONLY subtle `.bg-staff` (repeating staff lines ~0.018 opacity) + `.bg-vignette`. The earlier canvas particles, glow-orbs, and floating-note elements were REMOVED in the redesign — the design brief explicitly said avoid flashy/neon/gaming. Keep music-themed touches understated (staff-line dividers, 𝄞 watermark, piano-key motifs).
**Why:** redesign brief wanted premium/understated, not flashy. Don't reintroduce heavy glow/particles.

## Practice flow
`pr` object holds state: topic, difficulty, sessionLength, qIdx, score, times[], results[].
Flow: `startPractice()` → `loadQuestion()` → `submitAnswer()` → `nextQuestion()` → `showResults()` or loop.
Best scores saved per topic in localStorage `musicianator_v2.bestScores`.

## System prompt
GPT-4o is allowed general music knowledge fallback (not restricted to PDFs only). User explicitly requested this.
