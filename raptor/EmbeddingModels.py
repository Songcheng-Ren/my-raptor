import logging
import os
from abc import ABC, abstractmethod

from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_random_exponential

logging.basicConfig(format="%(asctime)s - %(message)s", level=logging.INFO)


class BaseEmbeddingModel(ABC):
    @abstractmethod
    def create_embedding(self, text):
        pass

    def create_embeddings(self, texts, batch_size=None):
        _ = batch_size
        return [self.create_embedding(text) for text in texts]


class OpenAIEmbeddingModel(BaseEmbeddingModel):
    def __init__(self, model="text-embedding-ada-002"):
        api_key = os.environ.get("OPENAI_API_KEY")
        base_url = os.environ.get("OPENAI_BASE_URL") or os.environ.get("OPENAI_API_BASE")
        self.client = OpenAI(api_key=api_key, base_url=base_url) if (api_key or base_url) else OpenAI()
        self.model = os.environ.get("MODEL_NAME") or model

    @retry(wait=wait_random_exponential(min=1, max=20), stop=stop_after_attempt(6))
    def create_embedding(self, text):
        text = text.replace("\n", " ")
        return (
            self.client.embeddings.create(input=[text], model=self.model)
            .data[0]
            .embedding
        )


class SBertEmbeddingModel(BaseEmbeddingModel):
    def __init__(self, model_name="sentence-transformers/multi-qa-mpnet-base-cos-v1"):
        from transformers import AutoTokenizer, AutoModel
        import torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = os.environ.get("EMBEDDING_MODEL_NAME") or model_name
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModel.from_pretrained(self.model_name).to(self.device)

    def create_embedding(self, text):
        return self.create_embeddings([text], batch_size=1)[0]

    def create_embeddings(self, texts, batch_size=None):
        import torch
        from torch.nn.functional import normalize
        if batch_size is None:
            batch_size = int(os.environ.get("SBERT_BATCH_SIZE", "32"))

        embeddings = []
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start:start + batch_size]
            inputs = self.tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = self.model(**inputs)
            token_embeddings = outputs.last_hidden_state
            input_mask_expanded = (
                inputs["attention_mask"].unsqueeze(-1).expand(token_embeddings.size()).float()
            )
            sum_embeddings = (token_embeddings * input_mask_expanded).sum(dim=1)
            sum_mask = input_mask_expanded.sum(dim=1)
            mean_embeddings = sum_embeddings / torch.clamp(sum_mask, min=1e-9)
            mean_embeddings = normalize(mean_embeddings, p=2, dim=1)
            embeddings.extend(mean_embeddings.cpu().numpy().tolist())

        return embeddings
