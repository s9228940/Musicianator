import os
import json
import threading
import numpy as np
from flask import Flask, render_template, request, jsonify, Response, stream_with_context
from openai import OpenAI
import pdfplumber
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
    indexing_status["progress"] = f"Extracting text from {len(pdf_files)} PDFs…"
    print(f"Processing {len(pdf_files)} PDFs…")

    all_text_parts = []
    for i, pdf_file in enumerate(pdf_files, 1):
        indexing_status["progress"] = f"Reading PDF {i}/{len(pdf_files)}: {os.path.basename(pdf_file)}"
        print(f"  Extracting: {pdf_file}")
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
            response = client.embeddings.create(
                model="text-embedding-3-small",
                input=batch,
            )
            all_embeddings.extend([item.embedding for item in response.data])
        except Exception as e:
            print(f"Embedding error at batch {i}: {e}")
            continue
        done_count = min(i + batch_size, total)
        indexing_status["progress"] = f"Embedding passages… {done_count}/{total}"
        print(f"  Embedded {done_count}/{total}")

    chunks = all_chunks
    embeddings = all_embeddings

    try:
        with open(CACHE_FILE, "w") as f:
            json.dump({"chunks": chunks, "embeddings": embeddings}, f)
        print("Cache saved.")
    except Exception as e:
        print(f"Cache save failed: {e}")

    indexing_status["done"] = True
    indexing_status["chunks"] = len(chunks)
    indexing_status["progress"] = f"Ready — {len(chunks)} passages indexed"
    print(f"Done! {len(chunks)} chunks indexed.")


def search(query, top_k=6, min_score=0.35):
    if not embeddings:
        return [], 0.0
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=[query],
    )
    query_emb = response.data[0].embedding
    scores = [cosine_similarity(query_emb, emb) for emb in embeddings]
    top_indices = np.argsort(scores)[-top_k:][::-1]
    results = [(chunks[i], scores[i]) for i in top_indices if scores[i] >= min_score]
    best_score = scores[top_indices[0]] if len(top_indices) > 0 else 0.0
    return [chunk for chunk, _ in results], best_score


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


@app.route("/chat", methods=["POST"])
def chat():
    if not indexing_status["done"]:
        return jsonify({"error": "Still indexing PDFs, please wait…"}), 503

    data = request.json
    messages = data.get("messages", [])
    if not messages:
        return jsonify({"error": "No messages provided"}), 400

    user_message = messages[-1]["content"]
    relevant_chunks, best_score = search(user_message)
    has_context = len(relevant_chunks) > 0
    context = "\n\n---\n\n".join(relevant_chunks) if has_context else ""

    if has_context:
        context_block = f"RELEVANT EXCERPTS FROM YOUR LIBRARY:\n\n{context}"
        answer_instruction = (
            "Answer using ONLY the excerpts above. "
            "Cite the source when you reference specific passages (e.g. \"In 'Take Five'…\" or \"The Music Theory Guide states…\"). "
            "Do not add information from outside this library."
        )
    else:
        context_block = "NO RELEVANT EXCERPTS FOUND."
        answer_instruction = (
            "The library does not contain relevant information for this question. "
            "Tell the user clearly that the piece or topic is not in your uploaded library. "
            "Do NOT answer from general knowledge — instead, list what IS available in the library "
            "and invite them to ask about those instead."
        )

    system_prompt = f"""You are an enthusiastic music theory teacher and jazz musician named "Maestro". You teach exclusively from an uploaded PDF library — you never draw on outside knowledge.

Your teaching style:
- Clear and approachable for beginners, but precise for advanced students
- Explain the "why" behind musical concepts, not just the "what"
- Encouraging and passionate about music
- Write chord names like Dm7, G7, Cmaj7

{context_block}

{answer_instruction}

Library contents (pieces and guides available):
All The Way, A Night to Remember, Autumn Leaves, Born To Be Blue, Fly Me to the Moon, Just the Two of Us, KOi Jazz, Key Signatures, Looney Tunes Theme, Manhattan, Maple Leaf Rag, Merry Go Round of Life, Midnight Swingin', Misty, Moon River, Moonlight Sonata 1st Movement, Music Theory Guide, Naima, Nancy With The Laughing Face, New York New York, Pirates of the Caribbean, Rhthym in Music, Roedy Black's Chord Progression Chart User Guide, Somewhere over the Rainbow, Take Five, Tea for Two, Tiger Rag, Uncle Yuh."""

    def generate():
        try:
            response = client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "system", "content": system_prompt}] + messages,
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


# Start indexing in background so the server starts immediately
threading.Thread(target=load_and_index_pdfs, daemon=True).start()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
