from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_openai import ChatOpenAI
from langchain_openai import OpenAIEmbeddings
from typing import Dict, List, Optional

# RAGAS imports
try:
    from ragas import SingleTurnSample
    from ragas.metrics import BleuScore, NonLLMContextPrecisionWithReference, ResponseRelevancy, Faithfulness, RougeScore
    from ragas import evaluate
    RAGAS_AVAILABLE = True
except ImportError:
    RAGAS_AVAILABLE = False

def evaluate_response_quality(question: str, answer: str, contexts: List[str],
                               reference: Optional[str] = None,
                               reference_contexts: Optional[List[str]] = None) -> Dict[str, float]:
    """Evaluate response quality using RAGAS metrics

    Always computes Response Relevancy and Faithfulness, since those only need
    (question, answer, retrieved contexts), which is all that's available during
    a live chat turn. BLEU/ROUGE and context precision require ground-truth
    references, so they only run when `reference`/`reference_contexts` are
    supplied (e.g. during batch evaluation against evaluation_dataset.txt).
    """
    if not RAGAS_AVAILABLE:
        return {"error": "RAGAS not available"}

    if not isinstance(question, str) or not question.strip():
        return {"error": "question must be a non-empty string"}
    if not isinstance(answer, str) or not answer.strip():
        return {"error": "answer must be a non-empty string"}

    if contexts is None:
        return {"error": "retrieved context must contain text"}
    if not isinstance(contexts, list) or not all(isinstance(c, str) for c in contexts):
        return {"error": "contexts must be a list of strings"}
    if len(contexts) == 0:
        return {"error": "retrieved context must contain text"}

    try:
        evaluator_llm = LangchainLLMWrapper(ChatOpenAI(model="gpt-4.1-mini"))
        evaluator_embeddings = LangchainEmbeddingsWrapper(
            OpenAIEmbeddings(model="text-embedding-3-small")
        )
    except Exception as e:
        return {"error": f"Failed to create evaluator LLM/embeddings: {e}"}

    sample = SingleTurnSample(
        user_input=question,
        response=answer,
        retrieved_contexts=contexts,
        reference=reference,
        reference_contexts=reference_contexts,
    )

    metrics = [
        ResponseRelevancy(llm=evaluator_llm, embeddings=evaluator_embeddings),
        Faithfulness(llm=evaluator_llm),
    ]
    results: Dict[str, float] = {}

    if reference:
        for optional_metric_cls in (BleuScore, RougeScore):
            try:
                metrics.append(optional_metric_cls())
            except Exception as e:
                results[f"{optional_metric_cls.__name__}_error"] = str(e)
    if reference_contexts:
        try:
            metrics.append(NonLLMContextPrecisionWithReference())
        except Exception as e:
            results["NonLLMContextPrecisionWithReference_error"] = str(e)

    for metric in metrics:
        try:
            results[metric.name] = float(metric.single_turn_score(sample))
        except Exception as e:
            results[f"{metric.name}_error"] = str(e)

    if not results:
        return {"error": "No metrics could be computed for this input"}

    return results
