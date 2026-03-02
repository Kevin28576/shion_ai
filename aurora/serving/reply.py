from __future__ import annotations


def generate_supportive_reply(message: str, sentiment: str, intensity: float) -> str:
    if not message.strip():
        return "我在。你可以慢慢說，我會幫你整理。"

    if sentiment == "negative":
        if intensity >= 4:
            return "聽起來你現在非常難受。我在這裡陪你，想先從最困擾的一件事開始嗎？"
        if intensity >= 2.5:
            return "我理解你現在不好受。要不要先說說剛剛發生了什麼？"
        return "我有聽到你的壓力，我們可以一步一步整理。"

    if sentiment == "positive":
        if intensity >= 4:
            return "太好了，這很值得慶祝。你最滿意的是哪個部分？"
        if intensity >= 2.5:
            return "看起來是個好進展。你覺得關鍵原因是什麼？"
        return "整體感覺不錯，想不想聊聊下一步？"

    if intensity >= 3.5:
        return "我理解你的感受很明確。你希望我先聽你說完，還是直接給建議？"
    return "收到，目前偏中性狀態。你想先聚焦哪一件事？"
