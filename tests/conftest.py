import sys
import types


class FakeEmbeddingModel:
    def __init__(self, model_name):
        self.model_name = model_name

    def encode(self, text, normalize_embeddings=True):
        return [0.1, 0.2, 0.3]


class FakeCrossEncoder:
    def __init__(self, model_name):
        self.model_name = model_name
        self.model = types.SimpleNamespace(
            config=types.SimpleNamespace(
                id2label={
                    0: "contradiction",
                    1: "entailment",
                    2: "neutral"
                }
            )
        )

    def predict(self, pairs):
        return [[0.1, 0.8, 0.1] for _ in pairs]


class FakeCollection:
    def count(self):
        return 3291


class FakeClient:
    def __init__(self, path):
        self.path = path

    def get_collection(self, name):
        return FakeCollection()


chromadb_mock = types.ModuleType("chromadb")
chromadb_mock.PersistentClient = FakeClient

sentence_transformers_mock = types.ModuleType("sentence_transformers")
sentence_transformers_mock.SentenceTransformer = FakeEmbeddingModel
sentence_transformers_mock.CrossEncoder = FakeCrossEncoder

sys.modules["chromadb"] = chromadb_mock
sys.modules["sentence_transformers"] = sentence_transformers_mock
