import gradio as gr

from synthesizer import Synthesizer

TTS_LANGUAGES = {
    "eng": "English",
    "mya": "Burmese",
    "vie": "Vietnamese",
}

TTS_EXAMPLES = [
    [
        "Hello! This is Interlink AI TTS Agent. Our advanced voice synthesis technology ensures natural and clear speech, making communication more efficient and accessible.",
        "eng English",
        "target_audio/male_01.wav",
    ],
    [
        "မင်္ဂလာပါ။ ဤသည်မှာ Interlink AI TTS Agent ဖြစ်ပါသည်။",
        "mya Burmese",
        "target_audio/female_04.wav",
    ],
    [
        "Xin chào! Đây là Interlink AI TTS Agent. Công nghệ tổng hợp giọng nói tiên tiến của chúng tôi đảm bảo giọng nói tự nhiên và rõ ràng.",
        "vie Vietnamese",
        "target_audio/female_01.wav",
    ],
]

synthesizer = Synthesizer()

app = gr.Interface(
    fn=synthesizer.synthesis,
    inputs=[
        gr.Text(label="Input text"),
        gr.Dropdown(
            [f"{code} {name}" for code, name in TTS_LANGUAGES.items()],
            label="Language",
            value="eng English",
        ),
        gr.Audio(
            source="upload",
            type="filepath",
            label="Target speaker (voice conversion)",
        ),
    ],
    outputs=[
        gr.Audio(label="Synthesized audio", type="filepath"),
        gr.Audio(label="Voice conversion audio", type="filepath"),
    ],
    examples=TTS_EXAMPLES,
    title="Interlink | Text to speech & Voice conversion",
    description="",
    allow_flagging="never",
)


if __name__ == "__main__":
    app.launch()
