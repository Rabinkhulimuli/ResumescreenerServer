import numpy as np
from typing import Union
import math


def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """
    Calculate cosine similarity between two vectors.
    Manually expands dot product and norm calculations.
    
    Args:
        vec1: First vector (1D array)
        vec2: Second vector (1D array)
    
    Returns:
        Cosine similarity score between -1 and 1
    """
    vec1 = np.asarray(vec1, dtype=np.float32)
    vec2 = np.asarray(vec2, dtype=np.float32)
    
    #  calculate dot product
    dot_product = 0.0
    for i in range(len(vec1)):
        dot_product += vec1[i] * vec2[i]
    
    #  calculate norm of vec1
    norm1_sum = 0.0
    for i in range(len(vec1)):
        norm1_sum += vec1[i] * vec1[i]
    norm1 = math.sqrt(norm1_sum)
    
    #  calculate norm of vec2
    norm2_sum = 0.0
    for i in range(len(vec2)):
        norm2_sum += vec2[i] * vec2[i]
    norm2 = math.sqrt(norm2_sum)
    
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    return float(dot_product / (norm1 * norm2))


def cosine_similarity_batch(
    query_embedding: np.ndarray, 
    embeddings: np.ndarray
) -> np.ndarray:
    """
    Calculate cosine similarity between a query embedding and multiple embeddings.
    Manually expands dot product and norm calculations.
    
    Args:
        query_embedding: Query embedding of shape (embedding_dim,) or (1, embedding_dim)
        embeddings: Multiple embeddings of shape (num_embeddings, embedding_dim)
    
    Returns:
        Array of cosine similarity scores of shape (num_embeddings,)
    """
    # Convert to numpy arrays with float32 dtype
    query_embedding = np.asarray(query_embedding, dtype=np.float32)
    embeddings = np.asarray(embeddings, dtype=np.float32)
    
    # Handle 2D query embedding (1, embedding_dim) -> (embedding_dim,)
    if query_embedding.ndim == 2:
        query_embedding = query_embedding.flatten()
    
    # Manually calculate query norm
    query_norm_sum = 0.0
    for val in query_embedding:
        query_norm_sum += val * val
    query_norm = math.sqrt(query_norm_sum)
    
    # Calculate similarities for each embedding
    similarities = []
    
    for embedding in embeddings:
        # Manually calculate dot product between query and current embedding
        dot_product = 0.0
        for i in range(len(query_embedding)):
            dot_product += query_embedding[i] * embedding[i]
        
        # Manually calculate embedding norm
        embedding_norm_sum = 0.0
        for val in embedding:
            embedding_norm_sum += val * val
        embedding_norm = math.sqrt(embedding_norm_sum)
        
        # Avoid division by zero
        if query_norm == 0 or embedding_norm == 0:
            similarities.append(0.0)
        else:
            similarity = dot_product / (query_norm * embedding_norm)
            similarities.append(similarity)
    
    return np.array(similarities, dtype=np.float32)
