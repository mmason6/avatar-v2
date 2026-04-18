import soundfile as sf
import sounddevice as sd

def play_wav(path: str):
    audio_np, sr = sf.read(path, dtype="float32")
    sd.play(audio_np, sr)
    sd.wait()