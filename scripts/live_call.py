import queue
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import sounddevice as sd
import soundfile as sf

from app.conversation.call_handler import CallHandler
from app.voice.text_to_speech import synthesize

SAMPLE_RATE = 16000
BLOCK = 1600            # 0.1 second
THRESHOLD = 0.02        # mic volume; sarigga pattukoka pothe marchandi
SILENCE_SECONDS = 1.5   # matladi aapina taruvata entha sepu wait
MAX_SECONDS = 20
LIVE_FILE = "data/call_audio/live.wav"


def record_until_silence():
    q = queue.Queue()

    def callback(indata, frames, time_info, status):
        q.put(indata.copy())

    chunks = []
    started = False
    silent_blocks = 0
    max_blocks = int(MAX_SECONDS * SAMPLE_RATE / BLOCK)
    silence_limit = int(SILENCE_SECONDS * SAMPLE_RATE / BLOCK)

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, blocksize=BLOCK,
                        dtype="float32", callback=callback):
        while True:
            block = q.get()
            volume = float(np.sqrt(np.mean(block ** 2)))
            if volume > THRESHOLD:
                started = True
                silent_blocks = 0
            elif started:
                silent_blocks += 1
            if started:
                chunks.append(block)
            if started and silent_blocks >= silence_limit:
                break
            if started and len(chunks) >= max_blocks:
                break

    audio = np.concatenate(chunks)
    sf.write(LIVE_FILE, audio, SAMPLE_RATE)
    return LIVE_FILE


def play(path):
    data, rate = sf.read(path)
    sd.play(data, rate)
    sd.wait()


def main():
    print("Models load avutunnayi, konchem wait cheyandi...")
    handler = CallHandler()
    greeting = handler.conversation.get_greeting()
    print("Assistant:", greeting)
    greet_path = synthesize(greeting, "data/call_audio/greeting.mp3")
    play(greet_path)
    print("Ready. Telugu lo matladandi. Aapadaniki Ctrl+C.")
    try:
        while True:
            print("\nListening...")
            path = record_until_silence()
            print("Processing...")
            start = time.time()
            caller, reply, reply_path = handler.handle_audio(path)
            print("Caller said:", caller)
            print("Assistant reply:", reply)
            print("Time taken: %.1f seconds" % (time.time() - start))
            play(reply_path)
    finally:
        handler.end_call()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
