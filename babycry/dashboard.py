from collections import deque
from datetime import datetime
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import spectrogram

class Dashboard:
    def __init__(self, camera=0, enable_camera=True, threshold=0.25):
        self.cap = cv2.VideoCapture(camera) if enable_camera else None
        self.threshold = threshold
        self.history = deque(maxlen=120)

    def _plots(self, audio, sr=16000):
        fig, axes = plt.subplots(2, 1, figsize=(6.4, 2.0), dpi=100)
        times = np.arange(len(audio)) / sr
        axes[0].plot(times, audio, linewidth=0.55)
        axes[0].set_title("LIVE AUDIO WAVEFORM", fontsize=8)
        axes[0].set_xlim(0, max(times[-1] if len(times) else 1, 1))
        axes[0].tick_params(labelsize=6)
        if len(audio) > 16:
            f, t, s = spectrogram(audio, fs=sr, nperseg=256, noverlap=192)
            axes[1].pcolormesh(t, f, 10*np.log10(s + 1e-10), shading="auto", cmap="inferno")
        axes[1].set_ylim(0, 5000)
        axes[1].set_title("AUDIO SPECTROGRAM", fontsize=8)
        axes[1].tick_params(labelsize=6)
        fig.tight_layout(pad=1)
        fig.canvas.draw()
        image = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        plt.close(fig)
        return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    def render(self, audio, result):
        is_cry = result["is_cry"]
        score = result["confidence"]
        self.history.append(score)
        bg = np.zeros((720, 1100, 3), dtype=np.uint8)
        bg[:] = (22, 27, 31)
        camera_frame = None
        if self.cap is not None and self.cap.isOpened():
            ok, frame = self.cap.read()
            if ok:
                camera_frame = cv2.resize(frame, (530, 300))
        if camera_frame is None:
            camera_frame = np.zeros((300, 530, 3), dtype=np.uint8)
            cv2.putText(camera_frame, "CAMERA FEED DISABLED / UNAVAILABLE",
                        (20, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)

        cv2.putText(bg, "BABY CRY DETECTION", (24, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (70, 240, 100), 2)
        status = "CRY DETECTED" if is_cry else "NO CRY"
        color = (50, 65, 245) if is_cry else (70, 190, 75)
        cv2.rectangle(bg, (24, 60), (540, 112), color, -1)
        cv2.putText(bg, status, (42, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255,255,255), 2)
        cv2.putText(bg, f"CONFIDENCE: {score*100:.1f}%", (570, 92),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (235,235,235), 2)

        bg[130:430, 24:554] = camera_frame
        plot = self._plots(audio)
        ph, pw = plot.shape[:2]
        bg[445:445+min(ph, 250), 24:24+min(pw, 640)] = cv2.resize(plot, (640, 250))
        cv2.putText(bg, "TOP AUDIO EVENTS", (700, 165),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80,220,255), 1)
        y = 200
        for item in result.get("top_labels", [])[:5]:
            cv2.putText(bg, f'{item["label"][:26]}  {item["score"]*100:.1f}%',
                        (700, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220,220,220), 1)
            y += 30
        cv2.putText(bg, datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    (700, 410), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160,190,190), 1)
        cv2.putText(bg, "Press Q to quit", (700, 455),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (170,170,170), 1)
        return bg

    def close(self):
        if self.cap is not None:
            self.cap.release()
