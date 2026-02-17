from python.helpers.api import ApiHandler, Request, Response
from python.helpers import runtime, settings, whisper


class Transcribe(ApiHandler):
    async def process(self, input: dict, request: Request) -> dict | Response:
        audio = input.get("audio")
        ctxid = input.get("ctxid", "")

        # Optional parameters
        language = input.get("language", None)
        task = input.get("task", "transcribe")  # "transcribe" or "translate"
        word_timestamps = input.get("word_timestamps", False)
        initial_prompt = input.get("initial_prompt", "")

        if ctxid:
            context = self.use_context(ctxid)

        set = settings.get_settings()
        model_name = set["stt_model_size"]  # type: ignore

        result = await whisper.transcribe(
            model_name,
            audio,  # type: ignore
            language=language,
            task=task,
            word_timestamps=word_timestamps,
            initial_prompt=initial_prompt,
        )
        return result


class TranscribeFile(ApiHandler):
    """Transcribe an audio file already on disk."""

    async def process(self, input: dict, request: Request) -> dict | Response:
        file_path = input.get("file_path", "")
        language = input.get("language", None)
        task = input.get("task", "transcribe")
        word_timestamps = input.get("word_timestamps", False)
        initial_prompt = input.get("initial_prompt", "")

        if not file_path:
            return {"error": "file_path is required", "success": False}

        set = settings.get_settings()
        model_name = set["stt_model_size"]  # type: ignore

        try:
            result = await whisper.transcribe_file(
                model_name,
                file_path,
                language=language,
                task=task,
                word_timestamps=word_timestamps,
                initial_prompt=initial_prompt,
            )
            return {**result, "success": True}
        except FileNotFoundError as e:
            return {"error": str(e), "success": False}
        except Exception as e:
            return {"error": str(e), "success": False}


class TranscribeDetectLanguage(ApiHandler):
    """Detect spoken language without full transcription."""

    async def process(self, input: dict, request: Request) -> dict | Response:
        audio = input.get("audio")
        if not audio:
            return {"error": "audio (base64) is required", "success": False}

        set = settings.get_settings()
        model_name = set["stt_model_size"]  # type: ignore

        try:
            result = await whisper.detect_language(model_name, audio)
            return {**result, "success": True}
        except Exception as e:
            return {"error": str(e), "success": False}


class TranscribeToSubtitles(ApiHandler):
    """Transcribe audio and return SRT or VTT subtitles."""

    async def process(self, input: dict, request: Request) -> dict | Response:
        file_path = input.get("file_path", "")
        language = input.get("language", None)
        subtitle_format = input.get("format", "srt")  # "srt" or "vtt"
        output_path = input.get("output_path", None)

        if not file_path:
            return {"error": "file_path is required", "success": False}

        set = settings.get_settings()
        model_name = set["stt_model_size"]  # type: ignore

        try:
            if subtitle_format == "vtt":
                result = await whisper.transcribe_to_vtt(
                    model_name, file_path, language=language, output_path=output_path
                )
            else:
                result = await whisper.transcribe_to_srt(
                    model_name, file_path, language=language, output_path=output_path
                )
            return {"subtitles": result, "format": subtitle_format, "success": True}
        except Exception as e:
            return {"error": str(e), "success": False}
