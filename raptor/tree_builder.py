import copy
import hashlib
import logging
import os
import pickle
from abc import abstractclassmethod
from typing import Dict, List, Optional, Set, Tuple

import openai
import tiktoken
from tenacity import retry, stop_after_attempt, wait_random_exponential

from .EmbeddingModels import BaseEmbeddingModel, OpenAIEmbeddingModel
from .SummarizationModels import (BaseSummarizationModel,
                                  GPT3TurboSummarizationModel)
from .tree_structures import Node, Tree
from .utils import (distances_from_embeddings, get_children, get_embeddings,
                    get_node_list, get_text,
                    indices_of_nearest_neighbors_from_distances, split_text)

logging.basicConfig(format="%(asctime)s - %(message)s", level=logging.INFO)


class TreeBuilderConfig:
    def __init__(
        self,
        tokenizer=None,
        max_tokens=None,
        num_layers=None,
        threshold=None,
        top_k=None,
        selection_mode=None,
        summarization_length=None,
        summarization_model=None,
        embedding_models=None,
        cluster_embedding_model=None,
    ):
        if tokenizer is None:
            tokenizer = tiktoken.get_encoding("cl100k_base")
        self.tokenizer = tokenizer

        if max_tokens is None:
            max_tokens = 100
        if not isinstance(max_tokens, int) or max_tokens < 1:
            raise ValueError("max_tokens must be an integer and at least 1")
        self.max_tokens = max_tokens

        if num_layers is None:
            num_layers = 5
        if not isinstance(num_layers, int) or num_layers < 1:
            raise ValueError("num_layers must be an integer and at least 1")
        self.num_layers = num_layers

        if threshold is None:
            threshold = 0.5
        if not isinstance(threshold, (int, float)) or not (0 <= threshold <= 1):
            raise ValueError("threshold must be a number between 0 and 1")
        self.threshold = threshold

        if top_k is None:
            top_k = 5
        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be an integer and at least 1")
        self.top_k = top_k

        if selection_mode is None:
            selection_mode = "top_k"
        if selection_mode not in ["top_k", "threshold"]:
            raise ValueError("selection_mode must be either 'top_k' or 'threshold'")
        self.selection_mode = selection_mode

        if summarization_length is None:
            summarization_length = 100
        self.summarization_length = summarization_length

        if summarization_model is None:
            summarization_model = GPT3TurboSummarizationModel()
        if not isinstance(summarization_model, BaseSummarizationModel):
            raise ValueError(
                "summarization_model must be an instance of BaseSummarizationModel"
            )
        self.summarization_model = summarization_model

        if embedding_models is None:
            embedding_models = {"OpenAI": OpenAIEmbeddingModel()}
        if not isinstance(embedding_models, dict):
            raise ValueError(
                "embedding_models must be a dictionary of model_name: instance pairs"
            )
        for model in embedding_models.values():
            if not isinstance(model, BaseEmbeddingModel):
                raise ValueError(
                    "All embedding models must be an instance of BaseEmbeddingModel"
                )
        self.embedding_models = embedding_models

        if cluster_embedding_model is None:
            cluster_embedding_model = "OpenAI"
        if cluster_embedding_model not in self.embedding_models:
            raise ValueError(
                "cluster_embedding_model must be a key in the embedding_models dictionary"
            )
        self.cluster_embedding_model = cluster_embedding_model

    def log_config(self):
        config_log = """
        TreeBuilderConfig:
            Tokenizer: {tokenizer}
            Max Tokens: {max_tokens}
            Num Layers: {num_layers}
            Threshold: {threshold}
            Top K: {top_k}
            Selection Mode: {selection_mode}
            Summarization Length: {summarization_length}
            Summarization Model: {summarization_model}
            Embedding Models: {embedding_models}
            Cluster Embedding Model: {cluster_embedding_model}
        """.format(
            tokenizer=self.tokenizer,
            max_tokens=self.max_tokens,
            num_layers=self.num_layers,
            threshold=self.threshold,
            top_k=self.top_k,
            selection_mode=self.selection_mode,
            summarization_length=self.summarization_length,
            summarization_model=self.summarization_model,
            embedding_models=self.embedding_models,
            cluster_embedding_model=self.cluster_embedding_model,
        )
        return config_log


class TreeBuilder:
    """
    The TreeBuilder class is responsible for building a hierarchical text abstraction
    structure, known as a "tree," using summarization models and
    embedding models.
    """

    def __init__(self, config) -> None:
        """Initializes the tokenizer, maximum tokens, number of layers, top-k value, threshold, and selection mode."""

        self.tokenizer = config.tokenizer
        self.max_tokens = config.max_tokens
        self.num_layers = config.num_layers
        self.top_k = config.top_k
        self.threshold = config.threshold
        self.selection_mode = config.selection_mode
        self.summarization_length = config.summarization_length
        self.summarization_model = config.summarization_model
        self.embedding_models = config.embedding_models
        self.cluster_embedding_model = config.cluster_embedding_model
        self.leaf_embedding_batch_size = max(
            1, int(os.environ.get("LEAF_EMBED_BATCH_SIZE", "32"))
        )

        logging.info(
            f"Successfully initialized TreeBuilder with Config {config.log_config()}"
        )

    def _embedding_model_signature(self):
        signature = {}
        for model_name, model in self.embedding_models.items():
            signature[model_name] = {
                "class": model.__class__.__name__,
                "model_name": getattr(model, "model_name", None),
            }
        return signature

    def _compute_chunks_hash(self, chunks: List[str]) -> str:
        digest = hashlib.sha256()
        for chunk in chunks:
            encoded = chunk.encode("utf-8", errors="ignore")
            digest.update(len(encoded).to_bytes(8, byteorder="big", signed=False))
            digest.update(encoded)
        return digest.hexdigest()

    def _load_leaf_nodes_cache(self, chunks: List[str], cache_path: Optional[str]):
        if not cache_path or not os.path.exists(cache_path):
            return None

        try:
            with open(cache_path, "rb") as f:
                payload = pickle.load(f)
        except Exception as e:
            logging.warning(f"Failed to load leaf cache {cache_path}: {e}")
            return None

        expected_hash = self._compute_chunks_hash(chunks)
        expected_signature = self._embedding_model_signature()

        if not isinstance(payload, dict):
            logging.info("Ignoring leaf cache with unexpected format")
            return None

        if payload.get("chunks_hash") != expected_hash:
            logging.info("Ignoring leaf cache because chunk hash changed")
            return None

        if payload.get("embedding_signature") != expected_signature:
            logging.info("Ignoring leaf cache because embedding model signature changed")
            return None

        leaf_nodes = payload.get("leaf_nodes")
        if not isinstance(leaf_nodes, dict):
            logging.info("Ignoring leaf cache because leaf_nodes payload is invalid")
            return None

        logging.info(f"Loaded {len(leaf_nodes)} cached leaf nodes from {cache_path}")
        return leaf_nodes

    def _save_leaf_nodes_cache(
        self, chunks: List[str], leaf_nodes: Dict[int, Node], cache_path: Optional[str]
    ):
        if not cache_path:
            return

        cache_dir = os.path.dirname(cache_path)
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)

        payload = {
            "chunks_hash": self._compute_chunks_hash(chunks),
            "embedding_signature": self._embedding_model_signature(),
            "leaf_nodes": leaf_nodes,
        }

        with open(cache_path, "wb") as f:
            pickle.dump(payload, f)

        logging.info(f"Saved {len(leaf_nodes)} leaf nodes to cache {cache_path}")

    def _create_leaf_nodes(
        self,
        chunks: List[str],
        use_multithreading: bool = True,
        leaf_nodes_cache_path: Optional[str] = None,
    ) -> Dict[int, Node]:
        cached_leaf_nodes = self._load_leaf_nodes_cache(chunks, leaf_nodes_cache_path)
        if cached_leaf_nodes is not None:
            return cached_leaf_nodes

        if use_multithreading:
            leaf_nodes = self.multithreaded_create_leaf_nodes(chunks)
        else:
            leaf_nodes = {}
            for index, text in enumerate(chunks):
                __, node = self.create_node(index, text)
                leaf_nodes[index] = node

        self._save_leaf_nodes_cache(chunks, leaf_nodes, leaf_nodes_cache_path)
        return leaf_nodes

    def create_node(
        self, index: int, text: str, children_indices: Optional[Set[int]] = None
    ) -> Tuple[int, Node]:
        """Creates a new node with the given index, text, and (optionally) children indices.

        Args:
            index (int): The index of the new node.
            text (str): The text associated with the new node.
            children_indices (Optional[Set[int]]): A set of indices representing the children of the new node.
                If not provided, an empty set will be used.

        Returns:
            Tuple[int, Node]: A tuple containing the index and the newly created node.
        """
        if children_indices is None:
            children_indices = set()

        embeddings = {
            model_name: model.create_embedding(text)
            for model_name, model in self.embedding_models.items()
        }
        return (index, Node(text, index, children_indices, embeddings))

    def create_embedding(self, text) -> List[float]:
        """
        Generates embeddings for the given text using the specified embedding model.

        Args:
            text (str): The text for which to generate embeddings.

        Returns:
            List[float]: The generated embeddings.
        """
        return self.embedding_models[self.cluster_embedding_model].create_embedding(
            text
        )

    def summarize(self, context, max_tokens=150) -> str:
        """
        Generates a summary of the input context using the specified summarization model.

        Args:
            context (str, optional): The context to summarize.
            max_tokens (int, optional): The maximum number of tokens in the generated summary. Defaults to 150.o

        Returns:
            str: The generated summary.
        """
        return self.summarization_model.summarize(context, max_tokens)

    def get_relevant_nodes(self, current_node, list_nodes) -> List[Node]:
        """
        Retrieves the top-k most relevant nodes to the current node from the list of nodes
        based on cosine distance in the embedding space.

        Args:
            current_node (Node): The current node.
            list_nodes (List[Node]): The list of nodes.

        Returns:
            List[Node]: The top-k most relevant nodes.
        """
        embeddings = get_embeddings(list_nodes, self.cluster_embedding_model)
        distances = distances_from_embeddings(
            current_node.embeddings[self.cluster_embedding_model], embeddings
        )
        indices = indices_of_nearest_neighbors_from_distances(distances)

        if self.selection_mode == "threshold":
            best_indices = [
                index for index in indices if distances[index] > self.threshold
            ]

        elif self.selection_mode == "top_k":
            best_indices = indices[: self.top_k]

        nodes_to_add = [list_nodes[idx] for idx in best_indices]

        return nodes_to_add

    def multithreaded_create_leaf_nodes(self, chunks: List[str]) -> Dict[int, Node]:
        """Creates leaf nodes from the given list of text chunks.

        Args:
            chunks (List[str]): A list of text chunks to be turned into leaf nodes.

        Returns:
            Dict[int, Node]: A dictionary mapping node indices to the corresponding leaf nodes.
        """
        total_chunks = len(chunks)
        embeddings_by_model = {}

        for model_name, model in self.embedding_models.items():
            logging.info(
                f"Creating leaf embeddings for model {model_name}: 0/{total_chunks}"
            )
            model_embeddings = []
            for start in range(0, total_chunks, self.leaf_embedding_batch_size):
                batch_chunks = chunks[start:start + self.leaf_embedding_batch_size]
                batch_embeddings = model.create_embeddings(
                    batch_chunks, batch_size=self.leaf_embedding_batch_size
                )
                if len(batch_embeddings) != len(batch_chunks):
                    raise ValueError(
                        f"Embedding model {model_name} returned {len(batch_embeddings)} embeddings for {len(batch_chunks)} chunks"
                    )
                model_embeddings.extend(batch_embeddings)
                done = min(start + len(batch_chunks), total_chunks)
                logging.info(
                    f"Creating leaf embeddings for model {model_name}: {done}/{total_chunks}"
                )
            embeddings_by_model[model_name] = model_embeddings

        leaf_nodes = {}
        for index, text in enumerate(chunks):
            embeddings = {
                model_name: embeddings_by_model[model_name][index]
                for model_name in self.embedding_models
            }
            leaf_nodes[index] = Node(text, index, set(), embeddings)
        return leaf_nodes

    def build_from_text(
        self,
        text: str,
        use_multithreading: bool = True,
        leaf_nodes_cache_path: Optional[str] = None,
    ) -> Tree:
        """Builds a golden tree from the input text, optionally using multithreading.

        Args:
            text (str): The input text.
            use_multithreading (bool, optional): Whether to use multithreading when creating leaf nodes.
                Default: True.

        Returns:
            Tree: The golden tree structure.
        """
        chunks = split_text(text, self.tokenizer, self.max_tokens)

        logging.info(f"Split text into {len(chunks)} chunks")
        logging.info("Creating Leaf Nodes")

        leaf_nodes = self._create_leaf_nodes(
            chunks,
            use_multithreading=use_multithreading,
            leaf_nodes_cache_path=leaf_nodes_cache_path,
        )

        layer_to_nodes = {0: list(leaf_nodes.values())}

        logging.info(f"Created {len(leaf_nodes)} Leaf Embeddings")

        logging.info("Building All Nodes")

        all_nodes = copy.deepcopy(leaf_nodes)

        root_nodes = self.construct_tree(all_nodes, all_nodes, layer_to_nodes)

        tree = Tree(all_nodes, root_nodes, leaf_nodes, self.num_layers, layer_to_nodes)

        return tree

    def build_from_chunks(
        self,
        chunks: List[str],
        use_multithreading: bool = True,
        leaf_nodes_cache_path: Optional[str] = None,
    ) -> Tree:
        """Builds a tree from a pre-chunked list of text segments."""
        normalized_chunks = [chunk for chunk in chunks if isinstance(chunk, str) and chunk.strip()]

        logging.info(f"Using {len(normalized_chunks)} precomputed chunks")
        logging.info("Creating Leaf Nodes")

        leaf_nodes = self._create_leaf_nodes(
            normalized_chunks,
            use_multithreading=use_multithreading,
            leaf_nodes_cache_path=leaf_nodes_cache_path,
        )

        layer_to_nodes = {0: list(leaf_nodes.values())}

        logging.info(f"Created {len(leaf_nodes)} Leaf Embeddings")
        logging.info("Building All Nodes")

        all_nodes = copy.deepcopy(leaf_nodes)
        root_nodes = self.construct_tree(all_nodes, all_nodes, layer_to_nodes)

        tree = Tree(all_nodes, root_nodes, leaf_nodes, self.num_layers, layer_to_nodes)
        return tree

    @abstractclassmethod
    def construct_tree(
        self,
        current_level_nodes: Dict[int, Node],
        all_tree_nodes: Dict[int, Node],
        layer_to_nodes: Dict[int, List[Node]],
        use_multithreading: bool = True,
    ) -> Dict[int, Node]:
        """
        Constructs the hierarchical tree structure layer by layer by iteratively summarizing groups
        of relevant nodes and updating the current_level_nodes and all_tree_nodes dictionaries at each step.

        Args:
            current_level_nodes (Dict[int, Node]): The current set of nodes.
            all_tree_nodes (Dict[int, Node]): The dictionary of all nodes.
            use_multithreading (bool): Whether to use multithreading to speed up the process.

        Returns:
            Dict[int, Node]: The final set of root nodes.
        """
        pass

        # logging.info("Using Transformer-like TreeBuilder")

        # def process_node(idx, current_level_nodes, new_level_nodes, all_tree_nodes, next_node_index, lock):
        #     relevant_nodes_chunk = self.get_relevant_nodes(
        #         current_level_nodes[idx], current_level_nodes
        #     )

        #     node_texts = get_text(relevant_nodes_chunk)

        #     summarized_text = self.summarize(
        #         context=node_texts,
        #         max_tokens=self.summarization_length,
        #     )

        #     logging.info(
        #         f"Node Texts Length: {len(self.tokenizer.encode(node_texts))}, Summarized Text Length: {len(self.tokenizer.encode(summarized_text))}"
        #     )

        #     next_node_index, new_parent_node = self.create_node(
        #         next_node_index,
        #         summarized_text,
        #         {node.index for node in relevant_nodes_chunk}
        #     )

        #     with lock:
        #         new_level_nodes[next_node_index] = new_parent_node

        # for layer in range(self.num_layers):
        #     logging.info(f"Constructing Layer {layer}: ")

        #     node_list_current_layer = get_node_list(current_level_nodes)
        #     next_node_index = len(all_tree_nodes)

        #     new_level_nodes = {}
        #     lock = Lock()

        #     if use_multithreading:
        #         with ThreadPoolExecutor() as executor:
        #             for idx in range(0, len(node_list_current_layer)):
        #                 executor.submit(process_node, idx, node_list_current_layer, new_level_nodes, all_tree_nodes, next_node_index, lock)
        #                 next_node_index += 1
        #             executor.shutdown(wait=True)
        #     else:
        #         for idx in range(0, len(node_list_current_layer)):
        #             process_node(idx, node_list_current_layer, new_level_nodes, all_tree_nodes, next_node_index, lock)

        #     layer_to_nodes[layer + 1] = list(new_level_nodes.values())
        #     current_level_nodes = new_level_nodes
        #     all_tree_nodes.update(new_level_nodes)

        # return new_level_nodes
