import argparse
import csv
import time
from pathlib import Path
import cv2
from babycry.classifier import BabyCryClassifier
from babycry.audio import record_chunk, load_audio_file
from babycry.dashboard import Dashboard
from babycry.config import CHUNK_SECONDS, DEFAULT_THRESHOLD, SAMPLE_RATE

def main():
    parser = argparse.ArgumentParser(description="Baby cry detection dashboard")
    parser.add_argument("--source", choices=["mic", "file"], default="mic")
    parser.add_argument("--audio", help="Audio file path when --source file")
    parser.add_argument("--camera", default="0", help="Camera index or 'none'")
    parser.add_argument("--chunk", type=float, default=CHUNK_SECONDS)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--device", default=None, help="Model device: cpu or cuda")
    parser.add_argument("--log", default="runs/events.csv")
    args = parser.parse_args()

    if args.source == "file" and not args.audio:
        parser.error("--audio is required with --source file")

    print("Loading AudioSet AST model; first run may download model files...")
    classifier = BabyCryClassifier(device=args.device)
    camera_enabled = args.camera.lower() != "none"
    camera = int(args.camera) if args.camera.isdigit() else args.camera
    dashboard = Dashboard(camera=camera, enable_camera=camera_enabled)
    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    audio_file = load_audio_file(args.audio) if args.source == "file" else None
    cursor = 0
    chunk_samples = int(args.chunk * SAMPLE_RATE)

    with log_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "is_cry", "confidence", "top_event"])
        try:
            while True:
                if args.source == "mic":
                    audio = record_chunk(args.chunk)
                else:
                    if cursor >= len(audio_file):
                        break
                    audio = audio_file[cursor:cursor + chunk_samples]
                    cursor += chunk_samples
                    if len(audio) < chunk_samples:
                        audio = audio.tolist() + [0.0] * (chunk_samples - len(audio))
                result = classifier.predict(audio)
                result["is_cry"] = result["confidence"] >= args.threshold
                top = result["top_labels"][0]["label"] if result["top_labels"] else ""
                writer.writerow([time.strftime("%Y-%m-%d %H:%M:%S"),
                                 int(result["is_cry"]), f'{result["confidence"]:.5f}', top])
                f.flush()
                view = dashboard.render(audio, result)
                cv2.imshow("Baby Cry Detection", view)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                if args.source == "file":
                    time.sleep(min(args.chunk, 1.0))
        finally:
            dashboard.close()
            cv2.destroyAllWindows()
    print(f"Event log saved: {log_path}")

if __name__ == "__main__":
    main()
