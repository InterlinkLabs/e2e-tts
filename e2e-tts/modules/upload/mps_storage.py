import os
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlparse

import requests

from .config.mps_config import mps_config, tts_config


class _MPSClient:
    def __init__(self, config: dict[str, str], timeout: float = 30.0) -> None:
        missing = [
            key
            for key in ("namespace", "secret_key", "host", "file_host")
            if not config.get(key)
        ]
        if missing:
            raise RuntimeError(
                "MPS storage configuration is incomplete: " + ", ".join(missing)
            )

        self.namespace = config["namespace"]
        self.secret_key = config["secret_key"]
        self.host = self._normalize_host(config["host"], default_scheme="http")
        self.file_host = self._normalize_host(
            config["file_host"], default_scheme="https"
        )
        self.timeout = timeout

    @staticmethod
    def _normalize_host(host: str, default_scheme: str) -> str:
        normalized = host.strip()
        if "://" not in normalized:
            normalized = f"{default_scheme}://{normalized}"

        parsed = urlparse(normalized)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise RuntimeError("MPS hosts must be valid HTTP(S) URLs")

        if parsed.scheme == "http" and os.getenv(
            "MPS_ALLOW_INSECURE_HTTP", "false"
        ).lower() not in {"1", "true", "yes"}:
            raise RuntimeError(
                "MPS storage requires HTTPS; set MPS_ALLOW_INSECURE_HTTP=true only for a trusted local network"
            )

        return normalized.rstrip("/")

    def _list(self, directory: str, page: int | None = None) -> dict[str, Any]:
        params: dict[str, Any] = {
            "secret_key": self.secret_key,
            "dirpath": directory,
        }
        if page is not None:
            params["page"] = page

        response = requests.get(
            f"{self.host}/_/ls",
            params=params,
            timeout=self.timeout,
        )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise RuntimeError("MPS list endpoint returned an invalid payload")
        return payload

    def _upload(self, local_file: str, remote_path: str) -> None:
        with Path(local_file).open("rb") as file_data:
            response = requests.post(
                f"{self.host}/_/upload",
                params={"secret_key": self.secret_key},
                data={
                    "convert": "false",
                    "filename": remote_path,
                    "overwrite": "true",
                },
                files={"filedata": (Path(local_file).name, file_data)},
                timeout=self.timeout,
            )
        response.raise_for_status()

    def _file_url(self, remote_path: str) -> str:
        return f"{self.file_host}/{quote(remote_path.lstrip('/'), safe='/')}"


class DefaultMPS(_MPSClient):
    def __init__(self, timeout: float = 30.0) -> None:
        super().__init__(mps_config, timeout=timeout)

    def ls(self, directory: str) -> dict[str, Any]:
        return self._list(directory)

    def upload(self, file: str) -> str:
        self._upload(file, file)
        return self._file_url(file)


class ServiceMPS(_MPSClient):
    def __init__(self, timeout: float = 30.0) -> None:
        super().__init__(tts_config, timeout=timeout)

    def ls(self, directory: str) -> bool:
        path = Path(directory)
        filename = path.name
        payload = self._list(str(path.parent))

        if filename in payload.get("files", []):
            return True

        page = payload.get("page", "1/1")
        try:
            total_pages = int(str(page).split("/")[-1])
        except (TypeError, ValueError) as error:
            raise RuntimeError("MPS list endpoint returned an invalid page value") from error

        for page_number in range(2, total_pages + 1):
            page_payload = self._list(str(path.parent), page=page_number)
            if filename in page_payload.get("files", []):
                return True

        return False

    def upload(self, file: str) -> str:
        remote_path = "/".join(Path(file).parts[2:])
        self._upload(file, remote_path)
        return self._file_url(remote_path)

    def delete(self, file: str) -> int:
        response = requests.delete(
            f"{self.host}/_/delete",
            params={"secret_key": self.secret_key, "filepath": file},
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.status_code
