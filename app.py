import os
import json
import threading
import uuid
import base64
import io
import numpy as np
from flask import Flask, render_template, request, jsonify, Response, stream_with_context
from openai import OpenAI
import pdfplumber
import pypdfium2 as pdfium
import glob

app = Flask(__name__)
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

chunks = []
embeddings = []
CACHE_FILE = "embeddings_cache.json"
indexing_status = {
    "done": False,
    "progress": "Starting…",
    "chunks": 0,
    "pdfs": 0,
}

uploaded_sheets = {}
library_page_cache = {}   # {(pdf_path, page_num): jpeg_bytes}


def extract_text_from_pdf(filepath):
    text_parts = []
    filename = os.path.basename(filepath)
    try:
        with pdfplumber.open(filepath) as pdf:
            for page_num, page in enumerate(pdf.pages, 1):
                text = page.extract_text()
                if text and text.strip():
                    text_parts.append(
                        f"[Source: {filename}, Page {page_num}]\n{text.strip()}"
                    )
    except Exception as e:
        print(f"Error extracting {filepath}: {e}")
    return text_parts


def pdf_to_images(filepath, max_pages=6):
    images = []
    try:
        doc = pdfium.PdfDocument(filepath)
        for i in range(min(len(doc), max_pages)):
            page = doc[i]
            bitmap = page.render(scale=2.0)
            pil_image = bitmap.to_pil()
            buf = io.BytesIO()
            pil_image.save(buf, format="JPEG", quality=82)
            images.append(base64.b64encode(buf.getvalue()).decode("utf-8"))
    except Exception as e:
        print(f"PDF to image error: {e}")
    return images


def chunk_text(text, chunk_size=600, overlap=80):
    words = text.split()
    result = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i : i + chunk_size])
        if chunk:
            result.append(chunk)
    return result


def cosine_similarity(a, b):
    a = np.array(a)
    b = np.array(b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def load_and_index_pdfs():
    global chunks, embeddings, indexing_status

    if os.path.exists(CACHE_FILE):
        print("Loading embeddings from cache…")
        indexing_status["progress"] = "Loading from cache…"
        try:
            with open(CACHE_FILE, "r") as f:
                cache = json.load(f)
            chunks = cache["chunks"]
            embeddings = cache["embeddings"]
            indexing_status["done"] = True
            indexing_status["chunks"] = len(chunks)
            indexing_status["progress"] = f"Ready — {len(chunks)} passages indexed"
            print(f"Loaded {len(chunks)} chunks from cache.")
            return
        except Exception as e:
            print(f"Cache load failed: {e}. Re-indexing…")

    pdf_files = sorted(glob.glob("*.pdf"))
    indexing_status["pdfs"] = len(pdf_files)
    print(f"Processing {len(pdf_files)} PDFs…")

    all_text_parts = []
    for i, pdf_file in enumerate(pdf_files, 1):
        indexing_status["progress"] = f"Reading PDF {i}/{len(pdf_files)}: {os.path.basename(pdf_file)}"
        parts = extract_text_from_pdf(pdf_file)
        all_text_parts.extend(parts)

    all_chunks = []
    for part in all_text_parts:
        all_chunks.extend(chunk_text(part))

    total = len(all_chunks)
    indexing_status["progress"] = f"Generating embeddings for {total} passages…"
    print(f"Created {total} chunks. Generating embeddings…")

    all_embeddings = []
    batch_size = 100
    for i in range(0, total, batch_size):
        batch = all_chunks[i : i + batch_size]
        try:
            response = client.embeddings.create(model="text-embedding-3-small", input=batch)
            all_embeddings.extend([item.embedding for item in response.data])
        except Exception as e:
            print(f"Embedding error at batch {i}: {e}")
            continue
        done_count = min(i + batch_size, total)
        indexing_status["progress"] = f"Embedding passages… {done_count}/{total}"

    chunks = all_chunks
    embeddings = all_embeddings

    try:
        with open(CACHE_FILE, "w") as f:
            json.dump({"chunks": chunks, "embeddings": embeddings}, f)
    except Exception as e:
        print(f"Cache save failed: {e}")

    indexing_status["done"] = True
    indexing_status["chunks"] = len(chunks)
    indexing_status["progress"] = f"Ready — {len(chunks)} passages indexed"
    print(f"Done! {len(chunks)} chunks indexed.")


def search(query, top_k=6, min_score=0.3):
    if not embeddings:
        return []
    response = client.embeddings.create(model="text-embedding-3-small", input=[query])
    query_emb = response.data[0].embedding
    scores = [cosine_similarity(query_emb, emb) for emb in embeddings]
    top_indices = np.argsort(scores)[-top_k:][::-1]
    return [chunks[i] for i in top_indices if scores[i] >= min_score]


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/status")
def status():
    pdf_files = glob.glob("*.pdf")
    return jsonify(
        {
            "ready": indexing_status["done"],
            "chunks": indexing_status["chunks"],
            "pdfs": len(pdf_files),
            "progress": indexing_status["progress"],
            "pdf_names": sorted([os.path.basename(f) for f in pdf_files]),
        }
    )


@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400
    file = request.files["file"]
    if not file.filename.lower().endswith(".pdf"):
        return jsonify({"error": "Only PDF files are supported"}), 400

    tmp_path = f"/tmp/{uuid.uuid4()}_{file.filename}"
    file.save(tmp_path)

    try:
        text_parts = extract_text_from_pdf(tmp_path)
        text = "\n\n".join(text_parts)
        images = pdf_to_images(tmp_path, max_pages=6)
        page_count = len(images)
    except Exception as e:
        return jsonify({"error": f"Failed to process PDF: {str(e)}"}), 500

    sheet_id = str(uuid.uuid4())
    uploaded_sheets[sheet_id] = {
        "filename": file.filename,
        "text": text,
        "images": images,
        "pages": page_count,
    }

    return jsonify({"sheet_id": sheet_id, "filename": file.filename, "pages": page_count})


@app.route("/chat", methods=["POST"])
def chat():
    data = request.json
    messages = data.get("messages", [])
    sheet_id = data.get("sheet_id")

    if not messages:
        return jsonify({"error": "No messages provided"}), 400

    user_message = messages[-1]["content"]
    relevant_chunks = search(user_message)
    library_context = "\n\n---\n\n".join(relevant_chunks) if relevant_chunks else "No closely matching library excerpts found."

    sheet = uploaded_sheets.get(sheet_id) if sheet_id else None

    if sheet:
        system_prompt = f"""You are Musici𝄞nator, an expert AI music theory teacher and musician. The user has uploaded sheet music for you to analyze.

Your teaching style:
- Thorough and precise when analyzing sheet music
- Explain notation, key signatures, time signatures, chord symbols, dynamics, tempo markings, and structure
- Encouraging and educational
- Write chord names like Dm7, G7, Cmaj7

The uploaded sheet music is: "{sheet['filename']}" ({sheet['pages']} page(s)).
{f"Extracted text from the score:{chr(10)}{sheet['text'][:3000]}" if sheet['text'].strip() else ""}

You also have relevant excerpts from the music library:
{library_context}

Answer any question about the uploaded sheet music. Reference specific measures, symbols, or markings you can see in the score."""
    else:
        system_prompt = f"""You are Musici𝄞nator, an expert AI music theory teacher and musician. You teach from a curated library of sheet music and music theory guides, and also draw on your broad musical expertise.

Your teaching style:
- Clear and approachable for beginners, but precise for advanced students
- Reference specific pieces from the library when relevant
- Explain the "why" behind musical concepts, not just the "what"
- Encouraging and passionate about music
- Write chord names like Dm7, G7, Cmaj7

Relevant excerpts from your library:
{library_context}

Instructions:
- Use library excerpts when relevant and cite the source (e.g. "In 'Take Five'…").
- If the library doesn't cover the topic, draw on your own musical knowledge."""

    api_messages = [{"role": "system", "content": system_prompt}]

    if sheet and sheet["images"]:
        image_content = [
            {"type": "text", "text": f"Sheet music uploaded: '{sheet['filename']}' — {sheet['pages']} page(s). Here are the pages:"}
        ]
        for img_b64 in sheet["images"]:
            image_content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{img_b64}", "detail": "high"},
            })
        api_messages.append({"role": "user", "content": image_content})
        api_messages.append({"role": "assistant", "content": f"I can see the sheet music for '{sheet['filename']}'. I'll analyze it and answer your questions!"})

    api_messages.extend(messages)

    def generate():
        try:
            response = client.chat.completions.create(
                model="gpt-4o",
                messages=api_messages,
                stream=True,
                temperature=0.7,
            )
            for chunk in response:
                delta = chunk.choices[0].delta.content
                if delta:
                    yield delta
        except Exception as e:
            yield f"\n\n[Error: {str(e)}]"

    return Response(stream_with_context(generate()), content_type="text/plain; charset=utf-8")


@app.route("/quiz", methods=["POST"])
def quiz():
    data = request.json
    topic = data.get("topic", "key signatures")
    difficulty = data.get("difficulty", "intermediate")

    prompt = f"""Generate a music theory quiz question about "{topic}" at {difficulty} level.

Return JSON with exactly these fields:
{{
  "question": "the question (clear and specific)",
  "answer": "the correct answer (concise)",
  "hint": "a helpful hint without giving away the answer",
  "explanation": "brief explanation of why this is the answer (1-2 sentences)"
}}

Topic guidance:
- key signatures: ask about number of sharps/flats, which notes are altered, relative keys
- chord progressions: ask about chord names in a key, what Roman numerals resolve to, common progressions. CRITICAL: always state the expected chord quality explicitly so the answer is unambiguous. For jazz progressions (e.g. ii-V-I), you MUST specify that the chords are SEVENTH chords — a ii-V-I in C major is Dm7-G7-Cmaj7, NOT Dm-G-C. Phrase the question like "Spell the ii-V-I progression in C major using seventh chords" so the student knows to include the sevenths. For basic diatonic triad questions, say "triads" explicitly
- intervals: ask about naming intervals between two notes, quality (major/minor/perfect), semitone count
- scales and modes: ask about scale construction, mode names, which notes belong in a scale
- rhythm and time signatures: ask about note values, beats per measure, rhythm patterns
- note names: ask about note positions on the staff, ledger lines, enharmonic equivalents
- chord types: ask about chord spelling (what notes are in a chord), chord quality identification

Make sure the answer is unambiguous and the question is answerable in 1-3 words or a short phrase.
Return ONLY valid JSON."""

    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.85,
            response_format={"type": "json_object"},
        )
        return jsonify(json.loads(response.choices[0].message.content))
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/check", methods=["POST"])
def check():
    data = request.json
    question = data.get("question", "")
    correct = data.get("correct_answer", "")
    user = data.get("user_answer", "")

    prompt = f"""Check if this music theory answer is correct. Be lenient — accept enharmonic equivalents, alternate spellings, reasonable paraphrases.

Question: {question}
Correct answer: {correct}
Student's answer: {user}

Examples of acceptable equivalents:
- "Bb" = "B flat" = "B♭"
- "C# major" = "Db major" (enharmonic)
- "4 sharps" is correct if answer is "F#, C#, G#, D#" and vice versa
- Minor variations in wording are fine

Return JSON: {{"correct": true/false, "feedback": "short encouraging message (1 sentence)"}}
Return ONLY valid JSON."""

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            response_format={"type": "json_object"},
        )
        return jsonify(json.loads(response.choices[0].message.content))
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.json
    piece_name = data.get("piece_name", "")
    sheet_id = data.get("sheet_id")

    context = ""
    if sheet_id and sheet_id in uploaded_sheets:
        context = uploaded_sheets[sheet_id].get("text", "")[:2500]
    if not context:
        relevant = search(piece_name, top_k=6, min_score=0.2)
        context = "\n\n".join(relevant)

    # Look up accurate factual info (composer, year, style) via web search.
    # The score text is most reliable for key/time/tempo; the web is most
    # reliable for composer/year/style, which the model otherwise hallucinates.
    web_info = ""
    try:
        web_resp = client.responses.create(
            model="gpt-4o",
            tools=[{"type": "web_search_preview"}],
            input=(
                f"Find accurate, factual information about the musical piece or song "
                f"titled \"{piece_name}\". Report: the composer(s) / songwriter(s), the "
                f"year it was written or first published, and its musical style or genre. "
                f"Be concise and only state facts you can verify. If you cannot find "
                f"reliable information, say 'No reliable information found.'"
            ),
        )
        web_info = (web_resp.output_text or "").strip()
    except Exception as e:
        print(f"Analyze web search failed: {e}")
        web_info = ""

    prompt = f"""Analyze the musical piece: "{piece_name}"

Text extracted from the actual sheet music (MOST reliable source for key, time signature, and any tempo marking that is literally printed on the score):
{context if context else "No score text available."}

Verified information from a web search (MOST reliable source for composer, year, and style):
{web_info if web_info else "No web information available."}

Return a JSON object with these fields. Use null when you genuinely do not know — DO NOT guess, invent, or approximate:
{{
  "key": "e.g. C# Minor — infer from the score's key signature/notes",
  "time_signature": "e.g. 4/4 — from the score",
  "tempo": "the tempo marking ACTUALLY printed on the score (e.g. 'Adagio', 'Medium Swing', '♩=120'); use null if no tempo marking appears in the score text — never invent one",
  "difficulty": "Beginner" or "Intermediate" or "Advanced",
  "sections": ["A", "B", "A'"],
  "composer": "use the verified web search info; null if it is uncertain or conflicting",
  "style": "e.g. Jazz, Classical, Ragtime — prefer the verified web info",
  "year": "the composition/publication year from the verified web info; null if uncertain"
}}

Rules:
- tempo: only report a marking that appears in the score text. If none is present, return null.
- composer and year: trust the verified web search info above over your own memory. If neither the score nor the web gives reliable info, return null rather than guessing.
- Return ONLY valid JSON, no markdown."""

    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            response_format={"type": "json_object"},
        )
        result = json.loads(response.choices[0].message.content)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/suggest", methods=["POST"])
def suggest():
    data = request.json
    piece_name = data.get("piece_name", "music theory")

    prompt = f"""Generate 4 specific, engaging music theory questions a student would ask about "{piece_name}".

Rules:
- Each question must be specific to this piece (not generic)
- Vary the topics: chords, key/scale, rhythm, structure, performance, history
- Keep each question under 12 words
- Make them genuinely curious and educational

Return ONLY a JSON array of 4 strings: ["q1", "q2", "q3", "q4"]"""

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.8,
        )
        content = response.choices[0].message.content.strip()
        if "```" in content:
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
        questions = json.loads(content.strip())
        return jsonify({"questions": questions[:4]})
    except Exception:
        return jsonify({"questions": [
            f"What key is {piece_name} in?",
            f"Explain the main chord progression",
            f"What time signature does it use?",
            f"What makes this piece musically interesting?",
        ]})


@app.route("/pdf-page")
def pdf_page():
    source = request.args.get("source", "")
    page_num = int(request.args.get("page", 0))

    if source == "upload":
        sheet_id = request.args.get("sheet_id", "")
        sheet = uploaded_sheets.get(sheet_id)
        if not sheet or page_num >= len(sheet.get("images", [])):
            return "Not found", 404
        img_bytes = base64.b64decode(sheet["images"][page_num])
        return Response(img_bytes, content_type="image/jpeg")

    elif source == "library":
        pdf_name = request.args.get("name", "")
        pdf_path = os.path.join(os.getcwd(), pdf_name)
        if not os.path.exists(pdf_path):
            return "Not found", 404
        is_thumb = request.args.get("thumb") in ("1", "true", "yes")
        cache_key = (pdf_path, page_num, "thumb" if is_thumb else "full")
        if cache_key in library_page_cache:
            return Response(library_page_cache[cache_key], content_type="image/jpeg")
        try:
            doc = pdfium.PdfDocument(pdf_path)
            if page_num >= len(doc):
                return "Page not found", 404
            page = doc[page_num]
            scale = 0.4 if is_thumb else 2.0
            quality = 70 if is_thumb else 85
            bitmap = page.render(scale=scale)
            pil_image = bitmap.to_pil()
            buf = io.BytesIO()
            pil_image.save(buf, format="JPEG", quality=quality)
            img_bytes = buf.getvalue()
            pil_image.close()
            library_page_cache[cache_key] = img_bytes
            return Response(img_bytes, content_type="image/jpeg")
        except Exception as e:
            return f"Error: {e}", 500

    return "Bad request", 400


@app.route("/pdf-info")
def pdf_info():
    source = request.args.get("source", "")
    if source == "upload":
        sheet_id = request.args.get("sheet_id", "")
        sheet = uploaded_sheets.get(sheet_id)
        if not sheet:
            return jsonify({"error": "Not found"}), 404
        return jsonify({"pages": sheet["pages"], "name": sheet["filename"]})
    elif source == "library":
        pdf_name = request.args.get("name", "")
        pdf_path = os.path.join(os.getcwd(), pdf_name)
        if not os.path.exists(pdf_path):
            return jsonify({"error": "Not found"}), 404
        try:
            doc = pdfium.PdfDocument(pdf_path)
            return jsonify({"pages": len(doc), "name": pdf_name.replace(".pdf", "")})
        except Exception as e:
            return jsonify({"error": str(e)}), 500
    return jsonify({"error": "Bad source"}), 400


threading.Thread(target=load_and_index_pdfs, daemon=True).start()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
