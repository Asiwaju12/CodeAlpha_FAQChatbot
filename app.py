from pathlib import Path

from flask import Flask, jsonify, render_template, request

from chatbot import FAQBot

app = Flask(__name__)
bot = FAQBot(Path(__file__).parent / "faqs.json")


@app.route("/")
def home():
    examples = [f["question"] for f in bot.faqs[:6]]
    return render_template("index.html", topic=bot.topic, examples=examples)


@app.route("/chat", methods=["POST"])
def chat():
    message = request.json.get("message", "")
    return jsonify(bot.get_response(message))


if __name__ == "__main__":
    app.run(debug=True)
