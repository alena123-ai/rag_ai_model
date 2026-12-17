"""
Локальный RAG-помощник для демэкзамена 09.02.13
Ollama + Qwen2.5:1.5b + ChromaDB (векторная БД) + Flask
Работает без интернета после установки.
"""

import os
import re
import chromadb
import requests
from flask import Flask, request, jsonify, render_template_string

# ==================== НАСТРОЙКИ ====================
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2.5:1.5b"
KB_DIR = "knowledge_base"
CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "demexam_knowledge"

# Параметры разбиения на чанки
CHUNK_SIZE = 500       # символов в чанке
CHUNK_OVERLAP = 80     # перекрытие между чанками

# Параметры векторного поиска
TOP_K = 3              # сколько чанков доставать из базы
MIN_SCORE = 0.25       # минимальная схожесть (0..1), ниже — считаем нерелевантным


# ==================== РАЗБИЕНИЕ ТЕКСТА НА ЧАНКИ ====================
def split_text_into_chunks(text: str, chunk_size: int = CHUNK_SIZE,
                           overlap: int = CHUNK_OVERLAP):
    """
    Режет текст на перекрывающиеся чанки.
    1) Разбиваем на предложения (по . ! ? и переносам строк).
    2) Склеиваем предложения в чанк, пока не достигнем chunk_size.
    3) При переходе к новому чанку добавляем хвост предыдущего (overlap),
       чтобы смысл на границе не терялся.
    """
    text = re.sub(r'\r\n', '\n', text).strip()
    if not text:
        return []

    sentences = re.split(r'(?<=[.!?])\s+|\n+', text)
    sentences = [s.strip() for s in sentences if s.strip()]

    chunks = []
    current = ""

    for sent in sentences:
        # Слишком длинное предложение — режем жёстко
        if len(sent) > chunk_size:
            if current:
                chunks.append(current.strip())
                current = ""
            for i in range(0, len(sent), chunk_size - overlap):
                piece = sent[i:i + chunk_size].strip()
                if piece:
                    chunks.append(piece)
            continue

        candidate = (current + " " + sent).strip() if current else sent
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current.strip())
            # Перекрытие: хвост предыдущего + новое предложение
            if overlap > 0 and current:
                tail = current[-overlap:]
                current = (tail + " " + sent).strip()
            else:
                current = sent

    if current.strip():
        chunks.append(current.strip())

    return chunks


# ==================== ЗАГРУЗКА В ВЕКТОРНУЮ БАЗУ ====================
def load_knowledge_base():
    """
    Читает все .txt из knowledge_base/, режет на чанки,
    превращает в эмбеддинги (ChromaDB делает это сама) и сохраняет в векторную БД.
    Коллекция пересоздаётся при каждом старте — чтобы подхватывать правки файлов.
    """
    client = chromadb.PersistentClient(path=CHROMA_PATH)

    # Пересоздаём коллекцию, чтобы не плодить дубли чанков
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    # Встроенная embedding-функция ChromaDB (работает офлайн, без интернета)
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},  # косинусная близость
    )

    if not os.path.isdir(KB_DIR):
        print(f"⚠️  Папка '{KB_DIR}' не найдена. Создай её и положи .txt файлы.")
        return collection

    documents, ids, metadatas = [], [], []

    for filename in sorted(os.listdir(KB_DIR)):
        if not filename.endswith(".txt"):
            continue
        filepath = os.path.join(KB_DIR, filename)
        with open(filepath, "r", encoding="utf-8") as f:
            text = f.read()

        chunks = split_text_into_chunks(text)
        for idx, chunk in enumerate(chunks):
            documents.append(chunk)
            ids.append(f"{filename}::chunk_{idx}")
            metadatas.append({"source": filename, "chunk": idx})

        print(f"  📄 {filename}: {len(chunks)} чанков")

    if documents:
        collection.add(documents=documents, ids=ids, metadatas=metadatas)
        print(f"✅ В векторную базу загружено чанков: {len(documents)}")
    else:
        print("⚠️  Не найдено ни одного .txt файла в knowledge_base/")

    return collection


# ==================== ВЕКТОРНЫЙ ПОИСК ====================
def vector_search(collection, question: str, top_k: int = TOP_K):
    """
    Ищет top_k ближайших чанков по косинусной близости.
    Возвращает список словарей: {text, source, score}.
    """
    try:
        results = collection.query(
            query_texts=[question],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
    except Exception as e:
        print(f"❌ Ошибка векторного поиска: {e}")
        return []

    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    dists = results.get("distances", [[]])[0]

    hits = []
    for doc, meta, dist in zip(docs, metas, dists):
        # При cosine-пространстве distance = 1 - cosine_similarity
        score = 1.0 - float(dist)
        if score >= MIN_SCORE:
            hits.append({
                "text": doc,
                "source": meta.get("source", "?"),
                "score": round(score, 3),
            })
    return hits


# ==================== ЗАПРОС К OLLAMA ====================
def ask_ollama(question: str, context: str) -> str:
    """
    Отправляет вопрос + найденный контекст в Qwen.
    Строгая инструкция: отвечать ТОЛЬКО по контексту.
    """
    prompt = f"""Ты — помощник студента на демэкзамене по специальности 09.02.13.
Отвечай на русском языке, кратко и по делу.

ПРАВИЛА:
1. Опирайся ТОЛЬКО на КОНТЕКСТ ниже.
2. Если в контексте нет ответа — напиши ровно: "В базе знаний нет ответа на этот вопрос".
3. Не выдумывай факты, которых нет в контексте.
4. Если можешь — приводи конкретные команды/примеры кода из контекста.

КОНТЕКСТ:
{context}

ВОПРОС: {question}

ОТВЕТ:"""

    try:
        resp = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL_NAME,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.1,   # минимум креатива — максимум фактов
                    "num_ctx": 4096,
                },
            },
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json().get("response", "").strip()
    except requests.exceptions.ConnectionError:
        return "❌ Ollama не запущена. Выполни в командной строке: ollama serve"
    except Exception as e:
        return f"❌ Ошибка при запросе к Ollama: {e}"


# ==================== ВЕБ-ИНТЕРФЕЙС ====================
app = Flask(__name__)
collection = load_knowledge_base()

HTML = """<!DOCTYPE html>
<html lang="ru">
<head>
    <meta charset="UTF-8">
    <title>ИИ-помощник демэкзамена</title>
    <style>
        * { box-sizing: border-box; }
        body { font-family: 'Segoe UI', Arial, sans-serif; max-width: 900px;
               margin: 0 auto; padding: 20px; background: #f5f7fa; }
        h1 { color: #2c5364; margin-bottom: 5px; }
        .sub { color: #636e72; margin-bottom: 20px; }
        .chat { border: 1px solid #dfe6e9; padding: 20px; height: 520px;
                overflow-y: auto; background: #fff; border-radius: 10px; }
        .msg { margin: 12px 0; padding: 12px 16px; border-radius: 12px;
               line-height: 1.55; white-space: pre-wrap; }
        .user { background: #e3f2fd; margin-left: 60px; }
        .bot  { background: #f1f8e9; margin-right: 60px; }
        .sources { font-size: 0.8em; color: #636e72; margin-top: 8px;
                   font-style: italic; border-top: 1px dashed #dfe6e9; padding-top: 6px; }
        .input-row { display: flex; gap: 10px; margin-top: 15px; }
        input[type=text] { flex: 1; padding: 12px; border-radius: 8px;
                           border: 1px solid #dfe6e9; font-size: 15px; }
        button { padding: 12px 24px; background: #2c5364; color: #fff;
                 border: none; border-radius: 8px; cursor: pointer; font-size: 15px; }
        button:hover { background: #203a43; }
        button:disabled { background: #b2bec3; cursor: not-allowed; }
    </style>
</head>
<body>
    <h1>🤖 ИИ-помощник демэкзамена 09.02.13</h1>
    <div class="sub">Отвечает строго по базе знаний: NLP, RAG, fine-tuning, Git, SQL, код</div>

    <div class="chat" id="chat"></div>

    <div class="input-row">
        <input type="text" id="msg" placeholder="Например: Что такое RAG?"
               onkeydown="if(event.key==='Enter') send()">
        <button id="btn" onclick="send()">Отправить</button>
    </div>

    <script>
        async function send() {
            const input = document.getElementById('msg');
            const btn = document.getElementById('btn');
            const chat = document.getElementById('chat');
            const text = input.value.trim();
            if (!text) return;

            chat.innerHTML += '<div class="msg user"><b>👨‍🎓 Ты:</b> ' + escapeHtml(text) + '</div>';
            input.value = '';
            btn.disabled = true;
            chat.scrollTop = chat.scrollHeight;

            const thinking = document.createElement('div');
            thinking.className = 'msg bot';
            thinking.innerHTML = '<b>🤖 ИИ:</b> <i>ищу в базе...</i>';
            chat.appendChild(thinking);
            chat.scrollTop = chat.scrollHeight;

            try {
                const resp = await fetch('/ask', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({question: text})
                });
                const data = await resp.json();

                let srcHtml = '';
                if (data.sources && data.sources.length) {
                    const list = data.sources
                        .map(s => s.source + ' (схожесть ' + s.score + ')')
                        .join(', ');
                    srcHtml = '<div class="sources">📚 Источники: ' + list + '</div>';
                }

                thinking.innerHTML = '<b>🤖 ИИ:</b> ' + escapeHtml(data.answer) + srcHtml;
            } catch (e) {
                thinking.innerHTML = '<b>🤖 ИИ:</b> ❌ Ошибка: ' + escapeHtml(String(e));
            }
            btn.disabled = false;
            chat.scrollTop = chat.scrollHeight;
        }

        function escapeHtml(s) {
            return s.replace(/[&<>"']/g, c => ({
                '&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'
            })[c]);
        }
    </script>
</body>
</html>"""


@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/ask", methods=["POST"])
def ask():
    question = (request.json or {}).get("question", "").strip()
    if not question:
        return jsonify({"answer": "Пустой вопрос.", "sources": []})

    # 1. Векторный поиск по базе знаний
    hits = vector_search(collection, question, top_k=TOP_K)

    if not hits:
        return jsonify({
            "answer": "В базе знаний нет информации по этому вопросу.",
            "sources": [],
        })

    # 2. Собираем контекст из найденных чанков
    context = "\n\n---\n\n".join(h["text"] for h in hits)

    # 3. Генерация ответа через Ollama (строго по контексту)
    answer = ask_ollama(question, context)

    # 4. Возвращаем ответ + источники с оценкой схожести
    sources = [{"source": h["source"], "score": h["score"]} for h in hits]
    return jsonify({"answer": answer, "sources": sources})


# ==================== ТОЧКА ВХОДА ====================
if __name__ == "__main__":
    print("\n🚀 Запуск RAG-помощника...")
    print(f"   Ollama:  {OLLAMA_URL}")
    print(f"   Модель:  {MODEL_NAME}")
    print(f"   Векторная БД: {CHROMA_PATH}")
    print(f"   Сайт:    http://localhost:8080\n")
    app.run(host="0.0.0.0", port=8080, debug=False)
