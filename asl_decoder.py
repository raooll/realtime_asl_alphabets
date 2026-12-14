import json
import numpy as np
from ai_edge_litert.interpreter import Interpreter


class ASLFingerspellingDecoder:
    def __init__(
        self,
        model_path="asl_word_decoder.tflite",
        vocab_path="character_to_prediction_index.json",
    ):
        self.interpreter = Interpreter(model_path=model_path, num_threads=4)
        self.interpreter.allocate_tensors()
        self.in_idx = self.interpreter.get_input_details()[0]["index"]
        self.out_idx = self.interpreter.get_output_details()[0]["index"]

        with open(vocab_path, encoding="utf-8") as f:
            char_to_idx = json.load(f)
        self.idx_to_char = {v: k for k, v in char_to_idx.items()}
        self.blank_idx = len(self.idx_to_char)

        self.buffer = []
        self.empty_count = 0
        self.current_word = ""

    def update(self, kps_norm_xy=None, is_left=False):
        """kps_norm_xy: (21, 2) float32 array normalized to [0..1] image width/height."""
        if kps_norm_xy is not None:
            self.empty_count = 0
            pts = np.asarray(kps_norm_xy, dtype=np.float32)[:, :2].copy()
            if is_left:
                pts[:, 0] = 1.0 - pts[:, 0]
            self.buffer.append(pts)
            if len(self.buffer) >= 160:
                return self._decode()
        else:
            self.empty_count += 1
            if self.empty_count >= 12 and len(self.buffer) >= 10:
                return self._decode()
        return self.current_word

    def _decode(self):
        pts = np.array(self.buffer, dtype=np.float32)
        self.buffer.clear()

        pts = pts - pts[:, 0:1, :]
        scale = np.linalg.norm(pts[:, 9, :], axis=-1, keepdims=True)[:, :, None]
        pts = pts / np.maximum(scale, 1e-4)

        vel = np.zeros_like(pts)
        vel[1:] = pts[1:] - pts[:-1]

        feats = np.concatenate([pts.reshape(-1, 42), vel.reshape(-1, 42)], axis=-1)
        inp = np.zeros((1, 160, 84), dtype=np.float32)
        t_len = min(len(feats), 160)
        inp[0, :t_len, :] = feats[:t_len]

        self.interpreter.set_tensor(self.in_idx, inp)
        self.interpreter.invoke()
        logits = self.interpreter.get_tensor(self.out_idx)[0]

        preds = np.argmax(logits, axis=-1)
        chars, prev = [], -1
        for p in preds:
            if p != self.blank_idx and p != prev:
                chars.append(self.idx_to_char.get(int(p), ""))
            prev = p
        self.current_word = "".join(chars)
        return self.current_word
