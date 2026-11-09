import numpy as np
import torch
from transformers import AutoFeatureExtractor, ASTForAudioClassification
from .config import MODEL_ID, SAMPLE_RATE, CRY_LABEL_KEYWORDS

class BabyCryClassifier:
    """AudioSet AST classifier. The first run downloads model weights from Hugging Face."""
    def __init__(self, model_id=MODEL_ID, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.extractor = AutoFeatureExtractor.from_pretrained(model_id)
        self.model = ASTForAudioClassification.from_pretrained(model_id).to(self.device)
        self.model.eval()
        self.cry_indices = []
        for idx, label in self.model.config.id2label.items():
            normalized = str(label).lower().replace("_", " ")
            if any(keyword in normalized for keyword in CRY_LABEL_KEYWORDS):
                self.cry_indices.append(int(idx))
        if not self.cry_indices:
            # Print labels to help adapt if a future checkpoint changes its label names.
            print("Warning: no explicit baby-cry label found in model labels.")
            print("Relevant labels:", [v for v in self.model.config.id2label.values()
                                      if "cry" in str(v).lower() or "baby" in str(v).lower()])

    @torch.inference_mode()
    def predict(self, audio):
        audio = np.asarray(audio, dtype=np.float32).flatten()
        if audio.size == 0:
            return {"is_cry": False, "confidence": 0.0, "top_labels": []}
        # AST feature extractor handles padding/truncation to its expected input duration.
        inputs = self.extractor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        logits = self.model(**inputs).logits[0]
        probs = torch.sigmoid(logits).detach().cpu().numpy()
        ranking = np.argsort(probs)[::-1][:5]
        labels = self.model.config.id2label
        top = [{"label": str(labels[int(i)]), "score": float(probs[int(i)])}
               for i in ranking]
        cry_score = float(max((probs[i] for i in self.cry_indices), default=0.0))
        return {
            "is_cry": cry_score >= 0.25,
            "confidence": cry_score,
            "top_labels": top,
        }
