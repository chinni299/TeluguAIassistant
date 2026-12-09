import time

import soundfile as sf

t = time.time()
from app.voice.speech_to_text import transcribe
print("Whisper model load: %.1f s" % (time.time() - t))

t = time.time()
text = transcribe("data/call_audio/test.m4a")
print("Whisper transcribe: %.1f s" % (time.time() - t))

from app.voice.text_to_speech import synthesize
t = time.time()
path = synthesize("అర్థమైంది. ఇది అత్యవసరమని నాయుడు గారికి వెంటనే తెలియజేస్తాను. ఆయన వీలైనంత త్వరగా మిమ్మల్ని సంప్రదిస్తారు.")
print("Voice generate: %.1f s" % (time.time() - t))

try:
    print("Voice length: %.1f s" % sf.info(path).duration)
except Exception as e:
    print("Voice length read avvaledu:", e)
