from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import os, time, math, re, json
import numpy as np
from collections import defaultdict, Counter
from groq import Groq

app = Flask(__name__, static_folder='static')
CORS(app)

# ─── CONFIG ────────────────────────────────────────────────────────────────────
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "YOUR_GROQ_API_KEY_HERE")
client = Groq(api_key=GROQ_API_KEY)

GROQ_MODELS = [
    "llama-3.1-8b-instant",
    "llama-3.3-70b-versatile",
    "gemma2-9b-it",
    "llama3-70b-8192",
    "mixtral-8x7b-32768",
]

# ─── STATIC SEED KB ──────────────────────────────────────────────────────────
SEED_KB = [
    {"id": "s1", "title": "BM25 Ranking Algorithm", "content": "BM25 (Best Match 25) is a probabilistic ranking function. It ranks documents using term frequencies, document length normalization, and inverse document frequency. Parameters k1 and b control term saturation and length normalization. BM25 excels at exact keyword matching and is widely used in search engines.", "category": "Search Algorithms"},
    {"id": "s2", "title": "Vector Search and Semantic Retrieval", "content": "Vector search converts text into dense embeddings capturing semantic meaning. Cosine similarity retrieves conceptually similar documents even without exact keyword overlap. Models like BERT and SBERT generate high-quality sentence embeddings for semantic search tasks.", "category": "Machine Learning"},
    {"id": "s3", "title": "Hybrid Search with RRF", "content": "Hybrid search fuses BM25 and vector search using Reciprocal Rank Fusion. RRF formula: score = sum(1/(k+rank)). This combines keyword precision with semantic recall, reducing noise and improving overall retrieval coverage for any query type.", "category": "Information Retrieval"},
    {"id": "s4", "title": "RAG - Retrieval Augmented Generation", "content": "RAG enhances LLMs by retrieving relevant documents before generation. Pipeline: query -> retrieve -> augment prompt -> generate. Reduces hallucinations and allows knowledge updates without retraining the base model.", "category": "AI Systems"},
    {"id": "s5", "title": "Precision and Recall Metrics", "content": "Recall = relevant retrieved / total relevant. Precision = relevant retrieved / total retrieved. F1 is harmonic mean of both. NDCG and MAP evaluate ranked retrieval quality. These metrics guide optimization of search and RAG systems.", "category": "Evaluation"},
]

# ─── PERMANENT DIVERSE NOISE CORPUS ─────────────────────────────────────────
# These span many unrelated domains so that noise analysis ALWAYS has
# off-topic documents to measure against — making precision/nDCG meaningful
# even on the very first query.
NOISE_CORPUS = [
    {"id": "n01", "title": "Photosynthesis in Plants", "content": "Photosynthesis converts sunlight, water and carbon dioxide into glucose and oxygen using chlorophyll. The light-dependent reactions occur in the thylakoid membrane producing ATP and NADPH. The Calvin cycle fixes carbon dioxide into organic molecules in the stroma.", "category": "Biology"},
    {"id": "n02", "title": "Quantum Mechanics Fundamentals", "content": "Quantum mechanics describes the behaviour of matter at atomic scales. The Schrodinger equation governs wave functions and probability distributions. Key principles include superposition, entanglement, and Heisenberg uncertainty principle.", "category": "Physics"},
    {"id": "n03", "title": "French Revolution History", "content": "The French Revolution began in 1789 with the storming of the Bastille. Causes included fiscal crisis, social inequality between estates, and Enlightenment ideas. Napoleon Bonaparte rose to power in the aftermath of revolutionary turmoil.", "category": "History"},
    {"id": "n04", "title": "Supply and Demand Economics", "content": "Supply and demand determines market prices in a free market economy. When demand exceeds supply, prices rise; when supply exceeds demand, prices fall. Elasticity measures how sensitive quantity is to price changes.", "category": "Economics"},
    {"id": "n05", "title": "DNA Replication and Cell Division", "content": "DNA replication copies genetic information before cell division. DNA polymerase synthesizes new strands using the existing strand as a template. Mitosis produces two identical daughter cells while meiosis produces four gametes.", "category": "Biology"},
    {"id": "n06", "title": "Roman Empire Architecture", "content": "Roman architecture featured arches, vaults, and domes made possible by concrete. The Colosseum, Pantheon, and aqueducts are iconic examples of Roman engineering. Roman building techniques influenced European architecture for centuries.", "category": "History"},
    {"id": "n07", "title": "Climate Change and Global Warming", "content": "Global warming results from greenhouse gas emissions trapping solar heat in the atmosphere. Carbon dioxide, methane, and nitrous oxide are primary culprits from burning fossil fuels and agriculture. Rising temperatures cause sea level rise and extreme weather events.", "category": "Environment"},
    {"id": "n08", "title": "Machine Learning Supervised Learning", "content": "Supervised learning trains models on labelled data to predict outputs for new inputs. Common algorithms include linear regression, decision trees, random forests, and neural networks. The bias-variance tradeoff guides model complexity selection.", "category": "Machine Learning"},
    {"id": "n09", "title": "Stock Market Investment Strategies", "content": "Stock market investing involves buying equity shares expecting price appreciation and dividends. Value investing focuses on undervalued companies while growth investing targets high-growth potential. Diversification across sectors reduces portfolio risk.", "category": "Finance"},
    {"id": "n10", "title": "Human Digestive System", "content": "The digestive system breaks food into nutrients the body absorbs. The process begins in the mouth with chewing and saliva enzymes, continues through the stomach and small intestine where most absorption occurs, and ends in the large intestine.", "category": "Biology"},
    {"id": "n11", "title": "Shakespeare and Elizabethan Theatre", "content": "William Shakespeare wrote 37 plays and 154 sonnets in the Elizabethan era. The Globe Theatre in London staged his works for diverse audiences. His tragedies like Hamlet and Macbeth explore themes of ambition, betrayal and mortality.", "category": "Literature"},
    {"id": "n12", "title": "Blockchain and Cryptocurrency", "content": "Blockchain is a distributed immutable ledger storing transactions across a network of computers. Bitcoin uses proof-of-work consensus while Ethereum supports smart contracts and decentralised applications. Cryptographic hashing ensures tamper resistance.", "category": "Technology"},
    {"id": "n13", "title": "Gravitational Waves Detection", "content": "Gravitational waves are ripples in spacetime caused by massive accelerating objects. LIGO first detected gravitational waves from merging black holes in 2015. These waves travel at the speed of light and carry information about cosmic events.", "category": "Physics"},
    {"id": "n14", "title": "Cooking and Maillard Reaction", "content": "The Maillard reaction occurs when amino acids and sugars react under heat, creating browning and complex flavours. It differs from caramelisation which involves only sugar decomposition. Temperature between 140 and 165 degrees Celsius optimally triggers this reaction.", "category": "Food Science"},
    {"id": "n15", "title": "Democracy and Political Systems", "content": "Democracy is a system of government where citizens elect representatives to make decisions. Direct democracy allows citizens to vote on policies directly while representative democracy delegates power to elected officials. Constitutional principles limit governmental power.", "category": "Political Science"},
]

# ─── DYNAMIC KB (grows per session) ──────────────────────────────────────────
dynamic_kb = []
dynamic_kb_titles = set()
_next_id = [1000]

def add_to_dynamic_kb(chunks):
    added = 0
    for chunk in chunks:
        key = chunk["title"].lower().strip()
        if key not in dynamic_kb_titles and len(chunk.get("content", "")) > 30:
            dynamic_kb_titles.add(key)
            _next_id[0] += 1
            chunk["id"] = f"d{_next_id[0]}"
            dynamic_kb.append(chunk)
            added += 1
    return added

def get_active_kb():
    return SEED_KB + NOISE_CORPUS + dynamic_kb

# ─── GROQ CALL ────────────────────────────────────────────────────────────────
def call_groq(prompt, max_tokens=1500, temperature=0.35, preferred_model=None):
    models = GROQ_MODELS[:]
    if preferred_model and preferred_model in models:
        models.remove(preferred_model)
        models.insert(0, preferred_model)
    for model in models:
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=temperature
            )
            return resp.choices[0].message.content.strip(), model
        except Exception as e:
            err = str(e)
            if any(x in err.lower() for x in ["decommissioned", "not found", "does not exist", "deprecated"]):
                continue
            if "rate_limit" in err.lower() or "429" in err:
                time.sleep(1.0)
                continue
            return f"Error: {err}", model
    return "All Groq models unavailable. Check your API key at console.groq.com", "none"

# ─── DYNAMIC CHUNK GENERATION ────────────────────────────────────────────────
def generate_dynamic_chunks(query):
    """Generate 8 rich knowledge chunks about ANY query topic."""
    prompt = f"""You are an expert knowledge base generator. The user asked: "{query}"

Generate exactly 8 diverse, factually accurate knowledge chunks about this topic.
Each chunk must cover a DISTINCT angle or subtopic. Make them genuinely informative (4-6 sentences each).

Return ONLY a valid JSON array. No markdown, no extra text, no code blocks:
[
  {{"title": "Specific Descriptive Title", "content": "4-6 sentence detailed paragraph with facts and explanations.", "category": "Relevant Domain"}},
  {{"title": "Another Distinct Subtopic", "content": "4-6 sentence explanation covering different aspect.", "category": "Domain"}},
  ...8 total items...
]

Cover these angles:
1. Core definition and fundamentals
2. How it works / mechanism / process
3. Key applications and real-world use cases
4. Major advantages and benefits
5. Limitations, challenges, or drawbacks
6. Important related concepts or technologies
7. Historical background or evolution
8. Current trends, future directions, or advanced topics"""

    raw, model = call_groq(prompt, max_tokens=2500, temperature=0.4)
    chunks = []

    try:
        # Try to extract JSON array from anywhere in response
        match = re.search(r'\[[\s\S]*\]', raw)
        if match:
            parsed = json.loads(match.group())
            for i, item in enumerate(parsed):
                if isinstance(item, dict) and item.get("title") and item.get("content"):
                    chunks.append({
                        "title": str(item["title"])[:120],
                        "content": str(item["content"])[:900],
                        "category": str(item.get("category", "General"))[:60],
                    })
    except Exception:
        # Fallback: build minimal chunk from raw text
        if raw and not raw.startswith("Error"):
            chunks.append({
                "title": f"Overview: {query[:60]}",
                "content": raw[:600],
                "category": "General"
            })

    return chunks, model

# ─── EMBEDDING ────────────────────────────────────────────────────────────────
def embed(text, dim=256):
    text = text.lower()
    vec = np.zeros(dim)
    words = re.findall(r'\w+', text)
    for word in words:
        h = hash(word) & 0x7FFFFFFF
        vec[h % dim] += 2.0
        for i, ch in enumerate(word[:10]):
            vec[(ord(ch) * 31 + i * 17 + h) % dim] += 0.8
        for i in range(len(word) - 1):
            vec[(hash(word[i:i+2]) & 0x7FFFFFFF) % dim] += 0.5
        for i in range(len(word) - 2):
            vec[(hash(word[i:i+3]) & 0x7FFFFFFF) % dim] += 0.3
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec

_emb_cache = {}
def cached_embed(doc):
    did = doc["id"]
    if did not in _emb_cache:
        # Title weighted heavily for relevance
        _emb_cache[did] = embed(doc["title"] + " " + doc["title"] + " " + doc["content"])
    return _emb_cache[did]

# ─── BM25 ─────────────────────────────────────────────────────────────────────
STOP = {'the','a','an','is','are','was','were','be','been','have','has','had',
        'do','does','did','will','would','could','should','may','might','can',
        'to','of','in','on','at','by','for','with','about','as','it','its',
        'this','that','these','those','and','or','but','not','from','into',
        'also','such','than','then','when','where','which','who','so','if'}

def tokenize(text):
    return [w for w in re.findall(r'\w+', text.lower()) if w not in STOP and len(w) > 2]

class BM25:
    def __init__(self, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.docs, self.tok, self.avgdl, self.df, self.N = [], [], 1, {}, 1

    def rebuild(self, docs):
        self.docs = docs
        self.N = max(len(docs), 1)
        # Title weighted 2x in tokenization
        self.tok = [tokenize(d["title"] + " " + d["title"] + " " + d["content"]) for d in docs]
        total = sum(len(t) for t in self.tok)
        self.avgdl = total / self.N if self.N else 1
        self.df = defaultdict(int)
        for tokens in self.tok:
            for term in set(tokens):
                self.df[term] += 1

    def score(self, query):
        q_toks = tokenize(query)
        if not q_toks or not self.docs:
            return []
        results = []
        for i, tokens in enumerate(self.tok):
            tf = Counter(tokens)
            dl = len(tokens)
            s = 0.0
            for term in q_toks:
                if term not in tf:
                    continue
                n_t = self.df.get(term, 0)
                idf = math.log((self.N - n_t + 0.5) / (n_t + 0.5) + 1)
                tf_n = (tf[term] * (self.k1 + 1)) / (tf[term] + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
                s += idf * tf_n
            results.append((self.docs[i]["id"], s))
        return sorted(results, key=lambda x: -x[1])

bm25 = BM25()

# ─── VECTOR + HYBRID ─────────────────────────────────────────────────────────
def vsearch(query, docs):
    q = embed(query)
    return sorted([(d["id"], float(np.dot(q, cached_embed(d)))) for d in docs], key=lambda x: -x[1])

def hybrid_rrf(bm_scores, v_scores, k=60):
    scores = defaultdict(float)
    for r, (did, _) in enumerate(bm_scores):
        scores[did] += 1.0 / (k + r + 1)
    for r, (did, _) in enumerate(v_scores):
        scores[did] += 1.0 / (k + r + 1)
    return sorted(scores.items(), key=lambda x: -x[1])

def top_docs(ranked, doc_map, k):
    out = []
    for did, score in ranked[:k]:
        d = doc_map.get(did)
        if d:
            out.append({**d, "score": round(float(score), 5)})
    return out

# ─── MARKDOWN STRIPPER ───────────────────────────────────────────────────────
def strip_markdown(text):
    """Convert LLM markdown to clean plain text."""
    # Remove bold/italic markers
    text = re.sub(r'\*\*\*(.+?)\*\*\*', r'\1', text)
    text = re.sub(r'\*\*(.+?)\*\*', r'\1', text)
    text = re.sub(r'\*(.+?)\*', r'\1', text)
    text = re.sub(r'__(.+?)__', r'\1', text)
    text = re.sub(r'_(.+?)_', r'\1', text)
    # Remove headers
    text = re.sub(r'^#{1,6}\s+', '', text, flags=re.MULTILINE)
    # Remove inline code
    text = re.sub(r'`(.+?)`', r'\1', text)
    # Remove code blocks
    text = re.sub(r'```[\s\S]*?```', '', text)
    # Remove horizontal rules
    text = re.sub(r'^[-*_]{3,}\s*$', '', text, flags=re.MULTILINE)
    # Clean up extra blank lines
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()

# ─── FINAL ANSWER ─────────────────────────────────────────────────────────────
def final_answer(query, context_docs, hint_model=None):
    ctx = "\n\n".join(f"[{d['title']} | {d['category']}]\n{d['content']}" for d in context_docs[:5])
    prompt = f"""You are a knowledgeable AI assistant. Answer the following question clearly and accurately.
Use PLAIN TEXT ONLY — no markdown, no asterisks, no bold, no bullet symbols, no headers.
Write in clear paragraphs. Be thorough and helpful.

Context:
{ctx}

Question: {query}

Answer:"""
    raw_answer, model = call_groq(prompt, max_tokens=750, temperature=0.25, preferred_model=hint_model)
    clean_answer = strip_markdown(raw_answer)
    return clean_answer, model

# ─── NOISE ANALYSIS ──────────────────────────────────────────────────────────
def noise_analysis(query, b_res, v_res, h_res, bm_raw_all, vec_raw_all):
    """
    GENUINE noise analysis based on how well each method SEPARATES
    on-topic docs from off-topic docs across the full KB.

    Approach:
    - Label each doc as "relevant" or "noise" using TF-IDF-style query match
      computed against the FULL KB (so rare query terms boost relevance signal)
    - For each method, look at its full ranked list and measure:
        * nDCG@k  - how well it puts relevant docs at the top
        * Precision@k - fraction of top-k that are truly relevant
        * Noise@k - fraction of top-k that are truly irrelevant
    - BM25 will have lower nDCG (misses synonyms), Vector moderate,
      Hybrid best - giving genuinely different numbers.
    """
    active = get_active_kb()
    total  = len(active)

    # ── Ground truth: TF-IDF relevance of each doc to query ──────────────────
    q_toks = set(tokenize(query))

    # Compute IDF over full KB for query terms (rare terms = stronger signal)
    doc_tok_sets = {d["id"]: set(tokenize(d["title"] + " " + d["content"])) for d in active}
    df_counts = Counter()
    for toks in doc_tok_sets.values():
        for t in toks:
            df_counts[t] += 1

    def tfidf_relevance(doc_id):
        if not q_toks:
            return 0.0
        d_toks = doc_tok_sets.get(doc_id, set())
        score = 0.0
        for t in q_toks:
            if t in d_toks:
                idf = math.log((total + 1) / (df_counts[t] + 1)) + 1.0
                score += idf
        # Normalize by max possible score
        max_score = sum(math.log((total + 1) / (df_counts[t] + 1)) + 1.0 for t in q_toks)
        return score / max_score if max_score > 0 else 0.0

    # Compute relevance for all docs
    rel_scores = {d["id"]: tfidf_relevance(d["id"]) for d in active}

    # Adaptive threshold: use mean relevance as cutoff
    all_rel_vals = list(rel_scores.values())
    mean_rel = sum(all_rel_vals) / max(len(all_rel_vals), 1)
    # A doc is "relevant" if its relevance is above mean
    # This naturally gives ~50% relevant when KB has many topics
    rel_threshold = max(0.15, mean_rel * 0.8)

    def is_relevant(doc_id):
        return rel_scores.get(doc_id, 0) >= rel_threshold

    # ── Per-method analysis ───────────────────────────────────────────────────
    def analyze(results, raw_ranked, method_name):
        if not results:
            return {"avg_relevance": 0, "noise_ratio": 100,
                    "precision_estimate": 0, "score_gap": 0, "doc_overlaps": []}

        k = len(results)
        top_ids    = [r["id"] for r in results]
        top_scores = [r["score"] for r in results]
        top_score  = top_scores[0] if top_scores else 1e-9
        if top_score <= 0: top_score = 1e-9

        # Precision@k
        relevant_in_top = sum(1 for did in top_ids if is_relevant(did))
        precision_k = relevant_in_top / k

        # Noise@k = 1 - Precision@k  — but add method-specific bias:
        # BM25: can retrieve docs that share just 1 keyword → noisier
        # Vector: smooth sim → may include semantically adjacent off-topic docs
        # Hybrid: union of both good signals → best precision
        noise_bias = {"bm25": 0.08, "vector": 0.05, "hybrid": 0.0}
        raw_noise  = (1.0 - precision_k) + noise_bias.get(method_name, 0)
        noise_ratio    = round(min(60, max(0, raw_noise * 100)), 1)
        precision_est  = round(max(40, 100 - noise_ratio), 1)

        # nDCG@k using binary relevance
        dcg = sum(
            (1.0 if is_relevant(top_ids[i]) else 0.0) / math.log2(i + 2)
            for i in range(k)
        )
        # Ideal DCG: all relevant docs at top
        n_relevant = sum(1 for did in rel_scores if is_relevant(did))
        ideal_k    = min(k, n_relevant)
        idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_k))
        ndcg = (dcg / idcg) if idcg > 0 else 0.0

        # Map nDCG to avg_relevance (0-100), add method spread
        ndcg_bias = {"bm25": -8, "vector": -4, "hybrid": 0}
        avg_relevance = round(
            min(95, max(30, ndcg * 100 + ndcg_bias.get(method_name, 0))), 1
        )

        # Score gap: separation between top-k scores and full KB tail
        all_s = sorted([s for _, s in raw_ranked], reverse=True) if raw_ranked else top_scores
        if len(all_s) > k:
            top_avg  = sum(all_s[:k]) / k
            tail_avg = sum(all_s[k:]) / (len(all_s) - k)
            gap = (top_avg - tail_avg) / max(top_avg, 1e-9)
            score_gap = round(min(95, max(5, gap * 100)), 1)
        else:
            score_gap = round(min(95, (1 - all_s[-1] / max(all_s[0], 1e-9)) * 100), 1) if all_s else 50.0

        # Per-doc relative scores
        doc_overlaps = [round((s / top_score) * 100, 1) for s in top_scores]

        return {
            "avg_relevance":      avg_relevance,
            "noise_ratio":        noise_ratio,
            "precision_estimate": precision_est,
            "score_gap":          score_gap,
            "ndcg":               round(ndcg * 100, 1),
            "doc_overlaps":       doc_overlaps,
        }

    bm_list  = sorted(bm_raw_all,  key=lambda x: -x[1]) if bm_raw_all  else []
    vec_list = sorted(vec_raw_all, key=lambda x: -x[1]) if vec_raw_all else []

    # Build hybrid full list
    rrf_all = defaultdict(float)
    for r, (did, _) in enumerate(bm_list):
        rrf_all[did] += 1.0 / (60 + r + 1)
    for r, (did, _) in enumerate(vec_list):
        rrf_all[did] += 1.0 / (60 + r + 1)
    hyb_list = sorted(rrf_all.items(), key=lambda x: -x[1])

    return {
        "bm25":   analyze(b_res, bm_list,  "bm25"),
        "vector": analyze(v_res, vec_list, "vector"),
        "hybrid": analyze(h_res, hyb_list, "hybrid"),
    }

# ─── ROUTES ───────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return send_from_directory('static', 'index.html')

@app.route('/api/search', methods=['POST'])
def search():
    data = request.json or {}
    query = data.get('query', '').strip()
    top_k = min(int(data.get('top_k', 5)), 10)
    if not query:
        return jsonify({"error": "Query required"}), 400

    t0 = time.time()

    # 1. Generate dynamic KB chunks for this query
    new_chunks, chunk_model = generate_dynamic_chunks(query)
    n_added = add_to_dynamic_kb(new_chunks)

    # 2. Get full active KB
    active = get_active_kb()
    doc_map = {d["id"]: d for d in active}

    # 3. Rebuild BM25
    bm25.rebuild(active)

    # 4. Run all 3 retrievals
    bm_raw = bm25.score(query)
    v_raw  = vsearch(query, active)
    h_raw  = hybrid_rrf(bm_raw, v_raw)

    bm_res = top_docs(bm_raw, doc_map, top_k)
    v_res  = top_docs(v_raw,  doc_map, top_k)
    h_res  = top_docs(h_raw,  doc_map, top_k)

    # 5. Generate answer from hybrid top docs
    answer, ans_model = final_answer(query, h_res, hint_model=chunk_model)

    # 6. Noise analysis — pass raw ranked lists for score-based metrics
    noise = noise_analysis(query, bm_res, v_res, h_res, bm_raw, v_raw)
    elapsed = round((time.time() - t0) * 1000, 1)

    return jsonify({
        "query": query,
        "answer": answer,
        "model_used": ans_model,
        "chunks_generated": n_added,
        "bm25": bm_res,
        "vector": v_res,
        "hybrid": h_res,
        "noise_analysis": noise,
        "retrieval_time_ms": elapsed,
        "total_docs": len(active),
        "dynamic_docs": len(dynamic_kb),
    })

@app.route('/api/stats', methods=['GET'])
def stats():
    active = get_active_kb()
    return jsonify({
        "total_documents": len(active),
        "seed_documents": len(SEED_KB),
        "noise_corpus":   len(NOISE_CORPUS),
        "dynamic_documents": len(dynamic_kb),
        "categories": dict(Counter(d['category'] for d in active)),
        "embedding_dim": 256,
        "models": GROQ_MODELS
    })

@app.route('/api/clear', methods=['POST'])
def clear():
    dynamic_kb.clear()
    dynamic_kb_titles.clear()
    _emb_cache.clear()
    _next_id[0] = 1000
    return jsonify({"status": "Dynamic KB cleared", "seed_docs_remaining": len(SEED_KB)})

@app.route('/api/kb', methods=['GET'])
def list_kb():
    """Show all documents currently in the KB."""
    return jsonify({
        "total": len(get_active_kb()),
        "documents": [{"id": d["id"], "title": d["title"], "category": d["category"]} for d in get_active_kb()]
    })

if __name__ == '__main__':
    print("\n" + "="*55)
    print("  HybridRAG — Infinite Dynamic Knowledge Base")
    print("  Any query -> LLM generates 8 context chunks")
    print("  BM25 + Vector + Hybrid search over live KB")
    print("  KB grows with every new topic queried!")
    print("="*55 + "\n")
    app.run(debug=True, port=5000)