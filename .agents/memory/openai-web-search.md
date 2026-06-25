---
name: OpenAI web search for factual accuracy
description: How to add live web search to OpenAI calls when the model hallucinates facts (composer, dates, etc.)
---

# OpenAI web search (Responses API)

To get accurate real-world facts the model otherwise hallucinates, use the Responses API with the web search tool — NOT chat.completions:

```python
r = client.responses.create(
    model="gpt-4o",
    tools=[{"type": "web_search_preview"}],
    input="natural-language question"
)
text = r.output_text  # plain string result
```

**Why:** GPT-4o invents composers/years/tempos for music pieces. Score text (PDF) is reliable for key/time/tempo actually printed; the web is reliable for composer/year/style. Feed both into a second JSON-mode chat.completions call and instruct it to prefer each source for its strength and return null rather than guess.

**How to apply:** Wrap the web call in try/except with an empty-string fallback so the endpoint still works if search fails/slow. It adds noticeable latency (a few seconds), so only use where accuracy matters (e.g. `/analyze`). web_search_preview cannot be combined with `response_format=json_object`, so do the search first (free-text), then a separate JSON call.
