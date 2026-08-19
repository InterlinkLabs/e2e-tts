import math
import os
from datetime import datetime
from uuid import uuid4

from loguru import logger
from TTS.api import TTS

from e2e_tts.src.api.inference import Synthesizer as SynthesizerVN


def gen_filename() -> str:
    """Return a collision-resistant filename for generated audio."""
    timestamp = datetime.now().strftime("%Y_%m_%d-%I_%M_%S_%p")
    return f"{timestamp}_{uuid4().hex}.wav"


class Synthesizer:
    """Coordinate the available multilingual TTS and voice-conversion models."""

    def __init__(self, output_dir: str = "outputs") -> None:
        os.makedirs(output_dir, exist_ok=True)

        english_model = TTS(model_name="tts_models/en/ljspeech/vits")
        burmese_model = TTS(model_name="tts_models/mya/fairseq/vits")
        vietnamese_model = SynthesizerVN(
            acoustic_path="e2e_tts/exps/acoustic/statedict.pt",
            vocoder_path="e2e_tts/exps/vocoder/statedict.pt",
            output_dir=output_dir,
        )

        self.model_dict = {
            "eng": english_model,
            "mya": burmese_model,
            "vie": vietnamese_model,
        }

        english_model.load_vc_model_by_name(
            "voice_conversion_models/multilingual/vctk/freevc24"
        )
        self.voice_conversion_model = english_model
        self.output_dir = output_dir

    @staticmethod
    def _normalize_language(language: str) -> str:
        if not isinstance(language, str) or not language.strip():
            raise ValueError("Language must be a non-empty string")
        return language.strip().split(maxsplit=1)[0].lower()

    @staticmethod
    def _normalize_speed(speed: float) -> float:
        try:
            normalized_speed = float(speed)
        except (TypeError, ValueError) as error:
            raise ValueError("Speed must be a finite positive number") from error

        if not math.isfinite(normalized_speed) or normalized_speed <= 0:
            raise ValueError("Speed must be a finite positive number")
        return normalized_speed

    def synthesis(
        self,
        text: str,
        language: str,
        target_filepath: str | None = None,
        speed: float = 1.0,
    ) -> tuple[str, str | None]:
        """Generate speech and optionally convert it to a target speaker's voice."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Text must be a non-empty string")

        language_code = self._normalize_language(language)
        speed_value = self._normalize_speed(speed)
        model = self.model_dict.get(language_code)
        if model is None:
            supported_languages = ", ".join(sorted(self.model_dict))
            raise ValueError(
                f"Unsupported language '{language_code}'. "
                f"Supported language codes: {supported_languages}"
            )

        logger.info(
            "Starting synthesis for language={}, speed={}, voice_conversion={}",
            language_code,
            speed_value,
            bool(target_filepath),
        )

        tts_output_filepath = os.path.join(self.output_dir, gen_filename())
        model.tts_to_file(
            text,
            file_path=tts_output_filepath,
            speed=speed_value,
        )

        if not target_filepath:
            return tts_output_filepath, None
        if not os.path.isfile(target_filepath):
            raise ValueError("The target speaker audio file does not exist")

        vc_output_filepath = os.path.join(self.output_dir, gen_filename())
        self.voice_conversion_model.voice_conversion_to_file(
            source_wav=tts_output_filepath,
            target_wav=target_filepath,
            file_path=vc_output_filepath,
        )
        return tts_output_filepath, vc_output_filepath

    def voice_conversion(self, src_filepath: str, target_filepath: str) -> str:
        """Convert the source audio to the target speaker's voice."""
        if not os.path.isfile(src_filepath) or not os.path.isfile(target_filepath):
            raise ValueError("Both source and target audio files must exist")

        save_filepath = os.path.join(self.output_dir, gen_filename())
        self.voice_conversion_model.voice_conversion_to_file(
            source_wav=src_filepath,
            target_wav=target_filepath,
            file_path=save_filepath,
        )
        return save_filepath
