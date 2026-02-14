import math
from collections import Counter

def compute_tfidf(documents):
    tf_list = []
    df = Counter()

    for doc in documents:
        tf = Counter(doc)
        tf_list.append(tf)
        for word in tf:
            df[word] += 1

    tfidf_vectors = []
    total_docs = len(documents)

    for tf in tf_list:
        vector = {}
        for word, freq in tf.items():
            tf_val = freq / sum(tf.values())
            idf = math.log(total_docs / (1 + df[word]))
            vector[word] = tf_val * idf
        tfidf_vectors.append(vector)

    return tfidf_vectors
