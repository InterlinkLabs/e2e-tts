import os


def _storage_config(prefix: str) -> dict[str, str]:
    return {
        "namespace": os.getenv(f"{prefix}_NAMESPACE", ""),
        "secret_key": os.getenv(f"{prefix}_SECRET_KEY", ""),
        "host": os.getenv(f"{prefix}_HOST", ""),
        "file_host": os.getenv(f"{prefix}_FILE_HOST", ""),
    }


mps_config = _storage_config("MPS_DEFAULT")
tts_config = _storage_config("MPS_TTS")
