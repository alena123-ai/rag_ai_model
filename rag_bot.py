"""
Локальный RAG-помощник для демэкзамена 09.02.13
Ollama + Qwen2.5:1.5b + ChromaDB + Flask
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

# Размер чанка в символах (примерно 3-4 предложения)
CHUNK_SIZE = 500
CHUNK_OVERLAP = 80  # перекрытие, чтобы не терять смысл на границах

# ==================== РАЗБИЕНИЕ НА ЧАНКИ ====================
def split_text_into_chunks(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
    """
    Разбивает текст на перекрывающиеся чанки.
    Сначала режем по абзацам/предложениям, потом склеиваем в чанки нужного размера.
    """
    # Нормализуем переводы строк
    text = re.sub(r'\r\n', '\n', text).strip()
    if not text:
        return []

    # Разбиваем на предложения (по . ! ? с учётом переносов строк)
    sentences = re.split(r'(?<=[.!?])\s+|\n+', text)
    sentences = [s.strip() for s in sentences if s.strip()]

    chunks = []
    current = ""

    for sent in sentences:
        # Если предложение само больше чанка — режем его жёстко
        if len(sent) > chunk_size:
            if current:
                chunks.append(current.strip())
                current = ""
            for i in range(0, len(sent), chunk_size - overlap):
                piece = sent[i:i + chunk_size]
                if piece.strip():
                    chunks.append(piece.strip())
            continue

        # Пробуем добавить предложение в текущий чанк
        candidate = (current + " " + sent).strip() if current else sent
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current.strip())
            # Начинаем новый чанк с перекрытием (хвост предыдущего)
            if overlap > 0 and current:
                tail = current[-overlap:]
                current = (tail + " " + sent).strip()
            else:
                current = sent

    if current.strip():
        chunks.append(current.strip())

    return chunks


# ==================== ЗАГРУЗКА БАЗЫ ЗНАНИЙ ====================
def load_knowledge_base():
    """
    Читает все .txt из knowledge_base/, режет на чанки и загружает в ChromaDB.
    Если коллекция уже есть — пересоздаёт (чтобы обновления файлов подхватывались).
    """
    client = chromadb.PersistentClient(path=CHROMA_PATH)

    # Удаляем старую коллекцию, чтобы не дублировать чанки при перезапуске
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.get_or_create_collection(COLLECTION_NAME)

    if not os.path.isdir(KB_DIR):
        print(f"⚠️  Папка '{KB_DIR}' не найдена. Создай её и положи .txt файлы.")
        return collection

    documents = []
    ids = []
    metadatas = []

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
        # ChromaDB сама сделает эмбеддинги (встроенная модель)
        collection.add(documents=documents, ids=ids, metadatas=metadatas)
        print(f"✅ Загружено чанков: {len(documents)}")
    else:
        print("⚠️  Не найдено ни одного .txt файла в knowledge_base/")

    return collection


# ==================== ЗАПРОС К OLLAMA ====================
def ask_ollama(question: str, context: str) -> str:
    """Отправляет вопрос + контекст в Ollama и возвращает ответ."""
    prompt = f"""Ты — помощник студента на демэкзамене по специальности 09.02.13.
Отвечай на русском языке, кратко и по делу, опираясь ТОЛЬКО на контекст ниже.
Если в контексте нет ответа — честно скажи: "В базе знаний нет ответа на этот вопрос".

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
                "options": {"temperature": 0.2, "num_ctx": 4096},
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
        .chat { border: 1px solid #dfe6e9; padding: 20px; height: 500px;
                overflow-y: auto; background: #fff; border-radius: 10px; }
        .msg { margin: 12px 0; padding: 12px 16px; border-radius: 12px;
               line-height: 1.5; white-space: pre-wrap; }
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
    <div class="sub">Задай вопрос по билетам, NLP, RAG, Git, SQL и т.д.</div>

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
            thinking.innerHTML = '<b>🤖 ИИ:</b> <i>думаю...</i>';
            chat.appendChild(thinking);
            chat.scrollTop = chat.scrollHeight;

            try {
                const resp = await fetch('/ask', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({question: text})
                });
                const data = await resp.json();
                thinking.innerHTML = '<b>🤖 ИИ:</b> ' + escapeHtml(data.answer) +
                    (data.sources && data.sources.length
                        ? '<div class="sources">📚 Источники: ' + data.sources.join(', ') + '</div>'
                        : '');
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

    # 1. Поиск релевантных чанков в ChromaDB
    try:
        results = collection.query(
            query_texts=[question],
            n_results=3,
        )
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
    except Exception as e:
        return jsonify({"answer": f"❌ Ошибка базы знаний: {e}", "sources": []})

    if not docs:
        return jsonify({"answer": "В базе знаний нет информации по этому вопросу.", "sources": []})

    context = "\n\n---\n\n".join(docs)
    # Уникальные имена файлов-источников
    sources = sorted({m.get("source", "?") for m in metas if m})

    # 2. Генерация ответа через Ollama
    answer = ask_ollama(question, context)

    return jsonify({"answer": answer, "sources": sources})


# ==================== ТОЧКА ВХОДА ====================
if __name__ == "__main__":
    print("\n🚀 Запуск RAG-помощника...")
    print(f"   Ollama: {OLLAMA_URL}")
    print(f"   Модель: {MODEL_NAME}")
    print(f"   База:   {CHROMA_PATH}")
    print(f"   Сайт:   http://localhost:8080\n")
    app.run(host="0.0.0.0", port=8080, debug=False)
