import math
import os
from datetime import datetime

import requests
import soundfile
from loguru import logger

from .utils import TTS, audio_speed_change


class Synthesizer:
    """Run Vietnamese text normalization and neural speech synthesis."""

    def __init__(
        self,
        acoustic_path: str,
        vocoder_path: str,
        output_dir: str = "outputs",
        normalization_timeout: float = 5.0,
    ) -> None:
        self.api_text_normalize = (
            "https://demo.corenlp.admicro.vn/tts-normalization"
        )
        self.normalization_timeout = normalization_timeout
        self.model = TTS(
            acoustic_path=acoustic_path,
            vocoder_path=vocoder_path,
        )
        os.makedirs(output_dir, exist_ok=True)
        self.output_dir = output_dir

    def tts_to_file(
        self, text: str, file_path: str, speed: float = 1.0
    ) -> str:
        return self.synthesis(text, file_path, speed)

    def _normalize_text(self, text: str) -> str:
        try:
            response = requests.post(
                self.api_text_normalize,
                json={"text": text},
                timeout=self.normalization_timeout,
            )
            response.raise_for_status()
            payload = response.json()
            normalized_text = payload.get("result") if isinstance(payload, dict) else None
            if isinstance(normalized_text, str) and normalized_text.strip():
                return normalized_text

            logger.warning("Text normalization returned an invalid response payload")
        except (requests.RequestException, ValueError, TypeError) as error:
            logger.warning(
                "Text normalization failed; using the original text: {}",
                type(error).__name__,
            )

        return text

    def synthesis(
        self,
        text: str,
        save_filepath: str | None = None,
        speed: float = 1.0,
        speaker_id: str = "hn_minhphuong",
        sr: int = 22050,
    ) -> str:
        """Synthesize non-empty text and return the generated WAV path."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Text must be a non-empty string")
        if not isinstance(speed, (int, float)) or not math.isfinite(speed) or speed <= 0:
            raise ValueError("Speed must be a finite positive number")

        normalized_text = self._normalize_text(text)
        if save_filepath is None:
            save_filepath = os.path.join(
                self.output_dir,
                datetime.now().strftime("%m_%d_%Y_%H_%M_%S") + ".wav",
            )
        os.makedirs(os.path.dirname(save_filepath) or ".", exist_ok=True)

        audio = self.model.inference(
            texts=[normalized_text],
            speaker_id=speaker_id,
            pitch_control=1.0,
            energy_control=1.0,
            duration_control=1.0,
            silence_distance=0.5,
        )
        soundfile.write(save_filepath, audio, samplerate=sr)

        if not math.isclose(float(speed), 1.0):
            save_filepath = audio_speed_change(
                save_filepath, speed_rate=float(speed)
            )

        return save_filepath
