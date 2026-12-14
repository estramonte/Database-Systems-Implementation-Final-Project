import librosa
import numpy as np

from mmdb.config import AUDIO_EMBEDDING_DIM
from mmdb.embeddings.base import Embedder, l2_normalize

_N_MFCC = 40
_SAMPLE_RATE = 22050


class AudioEmbedder(Embedder):
    dim = AUDIO_EMBEDDING_DIM

    def embed(self, path: str) -> np.ndarray:
        y, sr = librosa.load(path, sr=_SAMPLE_RATE, mono=True)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=_N_MFCC)
        vec = np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)]).astype(np.float32)
        assert vec.shape[0] == AUDIO_EMBEDDING_DIM
        return l2_normalize(vec)
