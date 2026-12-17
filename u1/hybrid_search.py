from langchain_community.retrievers import BM25Retriever


def reciprocal_rank_fusion(
    result_lists,
    k=60,
    top_n=4
):
    """
    Combine multiple ranked document lists using RRF.
    """

    scores = {}
    documents = {}

    for result_list in result_lists:
        for rank, doc in enumerate(result_list, start=1):

            # Identify the same chunk across retrievers
            key = (
                doc.metadata.get("source", ""),
                doc.metadata.get("page", ""),
                doc.metadata.get("paragraph", ""),
                doc.page_content
            )

            scores[key] = scores.get(key, 0) + 1 / (k + rank)
            documents[key] = doc

    ranked_keys = sorted(
        scores,
        key=lambda key: scores[key],
        reverse=True
    )

    return [documents[key] for key in ranked_keys[:top_n]]


def hybrid_search(
    question,
    all_chunks,
    vector_store,
    selected_file="All Documents",
    top_n=4
):
    """
    Combine BM25 keyword search and Chroma vector search.
    """

    # Apply document filtering
    if selected_file == "All Documents":
        filtered_chunks = all_chunks
        vector_filter = None
    else:
        filtered_chunks = [
            doc for doc in all_chunks
            if doc.metadata.get("source") == selected_file
        ]
        vector_filter = {"source": selected_file}

    if not filtered_chunks:
        return []

    # 1. BM25 keyword retrieval
    bm25_retriever = BM25Retriever.from_documents(
        filtered_chunks
    )
    bm25_retriever.k = top_n

    bm25_results = bm25_retriever.invoke(question)

    # 2. Vector retrieval
    search_kwargs = {"k": top_n}

    if vector_filter:
        search_kwargs["filter"] = vector_filter

    vector_retriever = vector_store.as_retriever(
        search_kwargs=search_kwargs
    )

    vector_results = vector_retriever.invoke(question)

    # 3. Combine using RRF
    final_results = reciprocal_rank_fusion(
        [bm25_results, vector_results],
        top_n=top_n
    )

    return final_results
