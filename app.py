"""
Local RAG Chatbot - Flask Web App
Run: python app.py
Then open http://127.0.0.1:5000 in your browser.

Fully offline: no internet connection or external API is used anywhere.
"""

from flask import Flask, render_template, request, jsonify
from chatbot.engine import RAGEngine

app = Flask(__name__)
engine = RAGEngine(data_dir="data", responses_path="pre_responses.json")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(force=True)
    query = data.get("message", "")
    result = engine.answer(query)
    return jsonify(result)


@app.route("/reload", methods=["POST"])
def reload_index():
    """Call this after adding/editing files in the data/ folder."""
    engine.reload_index()
    return jsonify({"status": "reloaded", "chunks_indexed": len(engine.chunks)})


if __name__ == "__main__":
    app.run(debug=True, port=5000)
