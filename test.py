import whisper
import time

print("Loading model...")
model = whisper.load_model("tiny")
print("Model loaded")

start = time.time()

print("Starting transcription...")

result = model.transcribe(
    "uploads/Sample1C.wav",
    fp16=False
)

print("Finished!")
print(result["text"])

print("Time:", time.time() - start)