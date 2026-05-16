import logging
import random
from abc import ABC, abstractmethod
from typing import List, Optional

import numpy as np
import tiktoken
import umap
from sklearn.mixture import GaussianMixture

# Initialize logging
logging.basicConfig(format="%(asctime)s - %(message)s", level=logging.INFO)

from .tree_structures import Node
# Import necessary methods from other modules
from .utils import get_embeddings

# Set a random seed for reproducibility
RANDOM_SEED = 224
random.seed(RANDOM_SEED)


def global_cluster_embeddings(
    embeddings: np.ndarray,
    dim: int,
    n_neighbors: Optional[int] = None,
    metric: str = "cosine",
) -> np.ndarray:
    if n_neighbors is None:
        n_neighbors = int((len(embeddings) - 1) ** 0.5)
    n_neighbors = max(2, min(n_neighbors, max(2, len(embeddings) - 1)))
    n_components = max(1, min(dim, max(1, len(embeddings) - 2)))
    reduced_embeddings = umap.UMAP(
        n_neighbors=n_neighbors, n_components=n_components, metric=metric, init="random", random_state=RANDOM_SEED
    ).fit_transform(embeddings)
    return reduced_embeddings


def local_cluster_embeddings(
    embeddings: np.ndarray, dim: int, num_neighbors: int = 10, metric: str = "cosine"
) -> np.ndarray:
    num_neighbors = max(2, min(num_neighbors, max(2, len(embeddings) - 1)))
    n_components = max(1, min(dim, max(1, len(embeddings) - 2)))
    reduced_embeddings = umap.UMAP(
        n_neighbors=num_neighbors, n_components=n_components, metric=metric, init="random", random_state=RANDOM_SEED
    ).fit_transform(embeddings)
    return reduced_embeddings


def get_optimal_clusters(
    embeddings: np.ndarray, max_clusters: int = 50, random_state: int = RANDOM_SEED, reg_covar: float = 1e-6
) -> int:
    if embeddings.ndim == 1:
        embeddings = embeddings.reshape(-1, 1)
    if len(embeddings) <= 1:
        return 1
    X = embeddings.astype(np.float64)
    X = X - X.mean(axis=0)
    std = X.std(axis=0)
    X = X / np.where(std == 0, 1.0, std)
    max_clusters = max(1, min(max_clusters, len(X)))
    n_candidates = np.arange(1, max_clusters + 1)
    bics = []
    valid_n = []
    for n in n_candidates:
        try:
            gm = GaussianMixture(
                n_components=n,
                random_state=random_state,
                reg_covar=reg_covar,
                init_params="kmeans",
            )
            gm.fit(X)
            bics.append(gm.bic(X))
            valid_n.append(n)
        except Exception:
            continue
    if len(bics) == 0:
        return 1
    optimal_clusters = valid_n[int(np.argmin(bics))]
    return int(optimal_clusters)


def GMM_cluster(embeddings: np.ndarray, threshold: float, random_state: int = 0, reg_covar: float = 1e-6):
    if embeddings.ndim == 1:
        embeddings = embeddings.reshape(-1, 1)
    X = embeddings.astype(np.float64)
    X = X - X.mean(axis=0)
    std = X.std(axis=0)
    X = X / np.where(std == 0, 1.0, std)
    n_clusters = get_optimal_clusters(X, random_state=random_state, reg_covar=reg_covar)
    while n_clusters >= 1:
        try:
            gm = GaussianMixture(
                n_components=n_clusters,
                random_state=random_state,
                reg_covar=reg_covar,
                init_params="kmeans",
            )
            gm.fit(X)
            probs = gm.predict_proba(X)
            labels = [np.where(prob > threshold)[0] for prob in probs]
            return labels, n_clusters
        except Exception:
            n_clusters -= 1
    labels = [np.array([0]) for _ in range(X.shape[0])]
    return labels, 1


def perform_clustering(
    embeddings: np.ndarray, dim: int, threshold: float, verbose: bool = False
) -> List[np.ndarray]:
    reduced_embeddings_global = global_cluster_embeddings(
        embeddings, max(1, min(dim, max(1, len(embeddings) - 2)))
    )
    global_clusters, n_global_clusters = GMM_cluster(
        reduced_embeddings_global, threshold
    )

    if verbose:
        logging.info(f"Global Clusters: {n_global_clusters}")

    all_local_clusters = [np.array([]) for _ in range(len(embeddings))]
    total_clusters = 0

    for i in range(n_global_clusters):
        global_cluster_embeddings_ = embeddings[
            np.array([i in gc for gc in global_clusters])
        ]
        if verbose:
            logging.info(
                f"Nodes in Global Cluster {i}: {len(global_cluster_embeddings_)}"
            )
        if len(global_cluster_embeddings_) == 0:
            continue
        if len(global_cluster_embeddings_) <= dim + 1:
            local_clusters = [np.array([0]) for _ in global_cluster_embeddings_]
            n_local_clusters = 1
        else:
            reduced_embeddings_local = local_cluster_embeddings(
                global_cluster_embeddings_, dim
            )
            local_clusters, n_local_clusters = GMM_cluster(
                reduced_embeddings_local, threshold
            )

        if verbose:
            logging.info(f"Local Clusters in Global Cluster {i}: {n_local_clusters}")

        for j in range(n_local_clusters):
            local_cluster_embeddings_ = global_cluster_embeddings_[
                np.array([j in lc for lc in local_clusters])
            ]
            indices = np.where(
                (embeddings == local_cluster_embeddings_[:, None]).all(-1)
            )[1]
            for idx in indices:
                all_local_clusters[idx] = np.append(
                    all_local_clusters[idx], j + total_clusters
                )

        total_clusters += n_local_clusters

    if verbose:
        logging.info(f"Total Clusters: {total_clusters}")
    return all_local_clusters


class ClusteringAlgorithm(ABC):
    @abstractmethod
    def perform_clustering(self, embeddings: np.ndarray, **kwargs) -> List[List[int]]:
        pass


class RAPTOR_Clustering(ClusteringAlgorithm):
    def perform_clustering(
        nodes: List[Node],
        embedding_model_name: str,
        max_length_in_cluster: int = 3500,
        tokenizer=None,
        reduction_dimension: int = 10,
        threshold: float = 0.1,
        verbose: bool = False,
        recursion_depth: int = 0,
        max_recursion_depth: int = 8,
    ) -> List[List[Node]]:
        if tokenizer is None:
            tokenizer = tiktoken.get_encoding("cl100k_base")
        if len(nodes) <= 1:
            return [nodes]

        if recursion_depth >= max_recursion_depth:
            if verbose:
                logging.info(
                    f"Stopping reclustering at max depth {max_recursion_depth} with {len(nodes)} nodes"
                )
            return [nodes]

        # Get the embeddings from the nodes
        embeddings = np.array([node.embeddings[embedding_model_name] for node in nodes])

        # Perform the clustering
        clusters = perform_clustering(
            embeddings, dim=reduction_dimension, threshold=threshold
        )

        # Initialize an empty list to store the clusters of nodes
        node_clusters = []

        # Iterate over each unique label in the clusters
        for label in np.unique(np.concatenate(clusters)):
            # Get the indices of the nodes that belong to this cluster
            indices = [i for i, cluster in enumerate(clusters) if label in cluster]

            # Add the corresponding nodes to the node_clusters list
            cluster_nodes = [nodes[i] for i in indices]

            # Base case: if the cluster only has one node, do not attempt to recluster it
            if len(cluster_nodes) == 1:
                node_clusters.append(cluster_nodes)
                continue

            # Calculate the total length of the text in the nodes
            total_length = sum(
                [len(tokenizer.encode(node.text)) for node in cluster_nodes]
            )

            # If the total length exceeds the maximum allowed length, recluster this cluster
            if total_length > max_length_in_cluster:
                if verbose:
                    logging.info(
                        f"reclustering cluster with {len(cluster_nodes)} nodes at depth {recursion_depth + 1}"
                    )
                reclustered = RAPTOR_Clustering.perform_clustering(
                    cluster_nodes,
                    embedding_model_name,
                    max_length_in_cluster=max_length_in_cluster,
                    tokenizer=tokenizer,
                    reduction_dimension=reduction_dimension,
                    threshold=threshold,
                    verbose=verbose,
                    recursion_depth=recursion_depth + 1,
                    max_recursion_depth=max_recursion_depth,
                )

                # Stop recursion if reclustering does not make progress.
                if len(reclustered) == 1 and len(reclustered[0]) == len(cluster_nodes):
                    if verbose:
                        logging.info(
                            f"Stopping reclustering due to no progress for cluster of size {len(cluster_nodes)}"
                        )
                    node_clusters.append(cluster_nodes)
                else:
                    node_clusters.extend(reclustered)
            else:
                node_clusters.append(cluster_nodes)

        return node_clusters
