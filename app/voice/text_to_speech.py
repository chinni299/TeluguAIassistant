import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import edge_tts

logger = logging.getLogger(__name__)

VOICE = "te-IN-MohanNeural"
BACKUP_VOICE = "te-IN-ShrutiNeural"


async def synthesize_async(
    text: str,
    output_path: str = "data/call_audio/reply.mp3",
) -> str:
    """Synthesize Telugu speech asynchronously with retry and backup voice fallback."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    clean_text = (text or "").strip()
    if not clean_text:
        raise ValueError("Cannot synthesize empty text.")

    last_error = None
    for voice in (VOICE, VOICE, BACKUP_VOICE):
        try:
            communicate = edge_tts.Communicate(clean_text, voice)
            await communicate.save(str(target))
            if target.exists() and target.stat().st_size > 0:
                return str(target)
        except Exception as exc:
            last_error = exc
            logger.warning("TTS attempt failed (%s): %s", voice, exc)
            await asyncio.sleep(0.4)

    raise RuntimeError(f"TTS failed after retries: {last_error}")


def synthesize(
    text: str,
    output_path: str = "data/call_audio/reply.mp3",
) -> str:
    """Synthesize Telugu speech synchronously, safe inside or outside an event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(synthesize_async(text, output_path))

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(asyncio.run, synthesize_async(text, output_path))
        return future.result()
