from __future__ import annotations

from aurora.serving.predictor import AuroraPredictor
from aurora.serving.reply import generate_supportive_reply


def main() -> None:
    predictor = AuroraPredictor()
    history: list[dict] = []

    while True:
        text = input("User: ").strip()
        if text.lower() in {"exit", "quit"}:
            break
        out = predictor.predict_dialogue(text, history)
        reply = generate_supportive_reply(text, out["sentiment"], out["intensity"])
        print(f"AI: {reply} ({out['sentiment']}, intensity={out['intensity']:.2f})")
        history.append({"role": "user", "content": text})
        history.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()
