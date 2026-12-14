import numpy as np
from PIL import Image

from mmdb.config import IMAGE_EMBEDDING_DIM
from mmdb.embeddings.base import Embedder, l2_normalize

_MODEL_NAME = "clip-ViT-B-32"


class ImageEmbedder(Embedder):
    dim = IMAGE_EMBEDDING_DIM

    def __init__(self):
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            # device="cpu": this torch/macOS combination crashes (an
            # uncaught NSException in libtorch_cpu's MPS linear kernel) the
            # first time a linear layer runs on the MPS (Apple GPU) backend.
            # CPU inference is slower but correct; see DECISIONS.md.
            self._model = SentenceTransformer(_MODEL_NAME, device="cpu")
        return self._model

    def embed(self, path: str) -> np.ndarray:
        model = self._load()
        image = Image.open(path).convert("RGB")
        vec = model.encode(image, convert_to_numpy=True, show_progress_bar=False)
        return l2_normalize(np.asarray(vec, dtype=np.float32))
