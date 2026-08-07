# Comparison of BM25, Dense, and Hybrid Retrieval for RAG and Related Models to GPT-4o

## Summary
BM25, dense, and hybrid retrieval methods each have distinct characteristics and roles in Retrieval-Augmented Generation (RAG). BM25 is a sparse retrieval method based on term matching, providing precision in exact keyword matches. Dense retrieval uses neural embeddings to capture semantic similarity, enabling retrieval of contextually relevant documents beyond exact term matches. Hybrid retrieval combines both BM25 and dense methods to leverage the strengths of each, improving retrieval accuracy and reducing hallucinations in RAG systems. GPT-4o is a multimodal large language model related to several other models including phi-3, qwen2-7b, mixtral-8*22b, qwen2-72b, and claude-3-sonnet.

## Retrieval Methods for RAG

### BM25 Retrieval
BM25 is a sparse retrieval technique that relies on term frequency and inverse document frequency to score documents based on exact keyword matches with the query. It is effective for precision in cases where query terms are unique or domain-specific. BM25 is often used in combination with dense retrieval to enhance overall retrieval performance by anchoring retrieval to entities and fields with exact matching capabilities. It is computationally efficient and interpretable but may miss semantically relevant documents that do not share exact terms with the query.[1](https://medium.com/@yashwanths_29644/retrieval-augmented-generation-rag-06-bm25-retriever-when-and-why-to-use-it-with-code-demo-132ed70c6bfd)

### Dense Retrieval
Dense retrieval encodes queries and documents into dense vector embeddings using neural networks, typically fine-tuned with contrastive learning to align query and document representations. This method captures semantic similarity, allowing retrieval of relevant documents even when there are no exact keyword overlaps. Dense passage retrieval (DPR) is a foundational approach in this category, improving RAG by reducing hallucinations and increasing factual accuracy. However, dense retrieval can be limited by the internal knowledge of the pre-trained model and may require large-scale training and fine-tuning to perform optimally.[2](https://arxiv.org/html/2402.11035v1)

### Hybrid Retrieval
Hybrid retrieval combines BM25 and dense retrieval methods to leverage the precision of exact keyword matching and the semantic understanding of dense embeddings. This approach runs BM25 and vector search in parallel, then fuses their ranked results, often using techniques like Reciprocal Rank Fusion (RRF). Hybrid retrieval improves the accuracy of RAG systems by ensuring that no useful information is overlooked, balancing literal and contextual understanding. It also helps reduce the computational cost and hallucination rate in large language models by providing more relevant context for generation.[3](https://medium.com/@bravekjh/hybrid-retrieval-augmented-generation-rag-a-practical-guide-dab74fc28ee9)

## Models Related to GPT-4o
According to the knowledge graph, GPT-4o is a multimodal large language model and serves as the primary backbone for main experiments. It is related to several other models, including:
- phi-3
- qwen2-7b
- mixtral-8*22b
- qwen2-72b
- claude-3-sonnet

GPT-4o is also categorized as an API large language model and a closed-source LLM. Additionally, GPT-4o-mini is a related model used in cross-model robustness analysis.[4]

## Sources
<a id="source-1"></a>1. [Retrieval Augmented Generation (RAG) 06 :- BM25 Retriever - When and Why to Use It (with Code Demo)](https://medium.com/@yashwanths_29644/retrieval-augmented-generation-rag-06-bm25-retriever-when-and-why-to-use-it-with-code-demo-132ed70c6bfd)

<a id="source-2"></a>2. [Retrieval-Augmented Generation: Is Dense Passage Retrieval Retrieving? (arXiv)](https://arxiv.org/html/2402.11035v1)

<a id="source-3"></a>3. [Hybrid Retrieval-Augmented Generation (RAG): A Practical Guide | Medium](https://medium.com/@bravekjh/hybrid-retrieval-augmented-generation-rag-a-practical-guide-dab74fc28ee9)

<a id="source-4"></a>4. Knowledge graph relations for GPT-4o