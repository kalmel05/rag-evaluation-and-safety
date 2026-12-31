"""Ground-truth document retrieval metrics, independent of an LLM judge."""
def retrieval_metrics(hits, relevant, k):
    if not relevant or k < 1:
        raise ValueError("Need relevant document IDs and positive k.")
    # Collapse repeated chunks from the same document in first-seen order.
    ranked = list(dict.fromkeys(h.chunk.document_id for h in hits))[:k]
    correct = [d in set(relevant) for d in ranked]
    return {
        "precision_at_k": sum(correct)/k,
        "recall_at_k": sum(correct)/len(set(relevant)),
        "reciprocal_rank": next((1/(i+1) for i,yes in enumerate(correct) if yes),0.0),
        "hit_at_k": float(any(correct)),
        "retrieved_document_ids": ranked,
    }

def average(rows):
    keys = ("precision_at_k","recall_at_k","reciprocal_rank","hit_at_k")
    return {key:sum(r["retrieval"][key] for r in rows)/len(rows) for key in keys} if rows else {}
