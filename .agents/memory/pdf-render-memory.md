---
name: PDF render memory / thumbnail scale
description: Why library PDF thumbnails must render at a small scale, and what crashes the dev server.
---

# PDF thumbnail rendering memory

Library sidebar thumbnails and the full score viewer share one endpoint (`/pdf-page?source=library`). Render the small sidebar thumbnails at a LOW scale (~0.4, JPEG q70) via a `thumb=1` query param, cached separately from the full-resolution (scale 2.0) viewer render. A thumbnail at scale 0.4 is ~1/25th the pixels of scale 2.0 (≈17KB vs ≈252KB).

**Why:** Rendering ~31 sheet-music PDFs at scale 2.0 on page load spikes memory and the OS kills the Flask process (logs cut off mid-request with NO Python traceback — the signature of an OOM kill, not a code error). Frontend lazy-loading (IntersectionObserver) alone was not enough; the per-render resolution had to drop too.

**How to apply:** Keep thumbnail scale small whenever rendering many PDF pages at once. Also call `pil_image.close()` after saving to free the buffer. The in-memory `library_page_cache` makes repeat loads cheap; the danger is the first cold burst of concurrent renders.

## Insights-panel score preview reuses the cached page-0 URL
The large preview tile in the right Insights panel (`#insight-preview-img`) points at the SAME `/pdf-page?...&page=0` URL the Score tab already preloads on piece select/upload, so it serves from browser cache — no extra render or memory hit. Keep it pointed at the full-res page-0 URL (not a new render) when adding similar previews.

## Gotcha: the screenshot/preview browser can OOM the app
Taking an `app_preview` screenshot launches a headless Chromium (hundreds of MB). On top of Flask + pdfium + numpy + loaded embeddings in this container, that combination can OOM-kill the Flask dev server right as the page loads — so a screenshot attempt returns ERR_CONNECTION_REFUSED even though the app is healthy. Verify health with lightweight `curl` (page + a few thumbnails + repeated checks over ~15s) instead of leaning on the screenshot tool when memory is tight.
