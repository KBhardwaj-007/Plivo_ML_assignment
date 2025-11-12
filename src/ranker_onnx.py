from typing import List, Tuple
import numpy as np
import re

# Optional imports guarded to allow partial environments
try:
    import onnxruntime as ort  # type: ignore
except Exception:
    ort = None

try:
    import torch
    from transformers import AutoTokenizer, AutoModelForMaskedLM
except Exception:
    torch = None
    AutoTokenizer = None
    AutoModelForMaskedLM = None

EMAIL_RE = re.compile(r'[\w\.\-+]+@[\w\.-]+\.[a-z]{2,}', flags=re.IGNORECASE)
NUM_RE = re.compile(r'[₹$]?\s?[0-9][0-9,\.]*')


class PseudoLikelihoodRanker:
    def __init__(
        self,
        model_name: str = "distilbert-base-uncased",
        onnx_path: str = None,
        device: str = "cpu",
        max_length: int = 64,
        max_masks: int = 24,
    ):
        self.max_length = max_length
        self.model_name = model_name
        self.onnx = None
        self.torch_model = None
        self.device = device
        self.tokenizer = None
        self.max_masks = max_masks

        if onnx_path and ort is not None:
            self._init_onnx(onnx_path)
        elif AutoTokenizer is not None and AutoModelForMaskedLM is not None:
            self._init_torch()
        else:
            raise RuntimeError(
                "Neither onnxruntime nor transformers/torch are available. Please install requirements."
            )

    def _init_onnx(self, onnx_path: str):
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = 1
        sess_options.inter_op_num_threads = 1
        self.onnx = ort.InferenceSession(
            onnx_path, sess_options=sess_options, providers=["CPUExecutionProvider"]
        )

    def _init_torch(self):
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.torch_model = AutoModelForMaskedLM.from_pretrained(self.model_name)
        self.torch_model.eval()
        self.torch_model.to(self.device)

    def _batch_mask_positions(
        self, input_ids: np.ndarray, attn: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Create a batch of masked sequences for selected positions."""
        mask_id = self.tokenizer.mask_token_id
        seq = input_ids[0]
        L = int(attn[0].sum())
        if L <= 2:
            return np.array([], dtype=np.int64), np.array([], dtype=np.int64), np.array([], dtype=np.int64)

        # candidate positions (skip first and last special tokens)
        positions = [i for i in range(1, L - 1)]

        # filter out punctuation tokens
        toks = [self.tokenizer.convert_ids_to_tokens(int(seq[i])) for i in positions]
        filtered_positions = [p for p, tok in zip(positions, toks) if re.match(r"^[A-Za-z0-9]", tok)]

        # cap and sample positions evenly
        if len(filtered_positions) > self.max_masks:
            step = max(1, len(filtered_positions) // self.max_masks)
            filtered_positions = filtered_positions[::step][: self.max_masks]

        if len(filtered_positions) == 0:
            return np.array([], dtype=np.int64), np.array([], dtype=np.int64), np.array([], dtype=np.int64)

        batch = np.repeat(seq[None, :], len(filtered_positions), axis=0)
        for i, pos in enumerate(filtered_positions):
            batch[i, pos] = mask_id
        batch_attn = np.repeat(attn, len(filtered_positions), axis=0)
        return batch, batch_attn, np.array(filtered_positions, dtype=np.int64)

    def _score_with_onnx(self, text: str) -> float:
        toks = self.tokenizer(text, return_tensors="np", truncation=True, max_length=self.max_length)
        input_ids = toks["input_ids"]
        attn = toks["attention_mask"]

        L = int(attn[0].sum())
        positions = list(range(1, L - 1))

        mask_id = self.tokenizer.mask_token_id
        seq = input_ids[0]
        total = 0.0

        for pos in positions:
            masked = seq.copy()
            orig_token_id = int(masked[pos])
            masked[pos] = mask_id

            ort_inputs = {
                "input_ids": masked[None, :].astype(np.int64),
                "attention_mask": attn.astype(np.int64),
            }

            logits = self.onnx.run(None, ort_inputs)[0]
            logits_pos = logits[0, pos, :]

            m = logits_pos.max()
            log_probs = logits_pos - m - np.log(np.exp(logits_pos - m).sum())
            total += float(log_probs[orig_token_id])

        return total

    def _score_with_torch(self, text: str) -> float:
        toks = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=self.max_length).to(
            self.device
        )
        input_ids = toks["input_ids"]
        attn = toks["attention_mask"]

        seq = input_ids[0]
        L = int(attn.sum())
        positions = list(range(1, L - 1))

        batch = seq.unsqueeze(0).repeat(len(positions), 1)
        for i, pos in enumerate(positions):
            batch[i, pos] = self.tokenizer.mask_token_id
        batch_attn = attn.repeat(len(positions), 1)

        with torch.no_grad():
            out = self.torch_model(input_ids=batch, attention_mask=batch_attn).logits
            orig = seq.unsqueeze(0).repeat(len(positions), 1)
            rows = torch.arange(len(positions))
            cols = torch.tensor(positions)
            token_ids = orig[rows, cols]
            logits_pos = out[rows, cols, :]
            log_probs = logits_pos.log_softmax(dim=-1)
            picked = log_probs[torch.arange(len(rows)), token_ids]

        return float(picked.sum().item())

    def score(self, sentences: List[str]) -> List[float]:
        return [
            self._score_with_onnx(s) if self.onnx is not None else self._score_with_torch(s)
            for s in sentences
        ]

    def choose_best(self, candidates: List[str]) -> str:
        if len(candidates) == 1:
            return candidates[0]
        scores = self.score(candidates)
        i = int(np.argmax(scores))
        return candidates[i]
