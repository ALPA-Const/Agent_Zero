# api/synthesize.py

from python.helpers.api import ApiHandler, Request, Response
from python.helpers import runtime, settings, kokoro_tts


class Synthesize(ApiHandler):
    async def process(self, input: dict, request: Request) -> dict | Response:
        text = input.get("text", "")
        ctxid = input.get("ctxid", "")

        # Optional overrides from the request
        voice = input.get("voice", None)
        speed = input.get("speed", None)
        output_format = input.get("format", "wav")
        sample_rate = input.get("sample_rate", kokoro_tts.DEFAULT_SAMPLE_RATE)
        ssml = input.get("ssml", False)

        if ctxid:
            context = self.use_context(ctxid)

        try:
            if ssml:
                # SSML-aware synthesis
                audio = await kokoro_tts.synthesize_ssml(
                    text,
                    voice=voice,
                    speed=float(speed) if speed is not None else None,
                )
                return {"audio": audio, "format": "wav", "success": True}

            # Standard synthesis — audio is chunked on the frontend for better flow
            audio = await kokoro_tts.synthesize_sentences(
                [text],
                voice=voice,
                speed=float(speed) if speed is not None else None,
                output_format=output_format,
                sample_rate=int(sample_rate),
            )
            return {
                "audio": audio,
                "format": output_format,
                "voice": voice or kokoro_tts.get_voice(),
                "speed": speed if speed is not None else kokoro_tts.get_speed(),
                "success": True,
            }
        except Exception as e:
            return {"error": str(e), "success": False}


class SynthesizeVoices(ApiHandler):
    """Return available TTS voices and current settings."""

    async def process(self, input: dict, request: Request) -> dict | Response:
        return {
            "voices": kokoro_tts.list_voices(),
            "current_voice": kokoro_tts.get_voice(),
            "current_speed": kokoro_tts.get_speed(),
            "supported_formats": list(kokoro_tts.SUPPORTED_FORMATS),
            "success": True,
        }


class SynthesizeSettings(ApiHandler):
    """Update global TTS voice / speed settings."""

    async def process(self, input: dict, request: Request) -> dict | Response:
        voice = input.get("voice")
        speed = input.get("speed")

        if voice:
            kokoro_tts.set_voice(voice)
        if speed is not None:
            kokoro_tts.set_speed(float(speed))

        return {
            "voice": kokoro_tts.get_voice(),
            "speed": kokoro_tts.get_speed(),
            "success": True,
        }