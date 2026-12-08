"""
Standalone Ragas evaluation for the HDB multi-agent graph.

Runs 3 sample queries through the compiled `graph`, collects:
  * the final generated answer      -> response
  * every tool output (SQL / search) -> retrieved_contexts
and scores them with Ragas Faithfulness + ResponseRelevancy, using OpenRouter
as the evaluator LLM (and OpenRouter embeddings for ResponseRelevancy).

Usage:
    python evaluate.py
"""
import asyncio
import os
import sys
from datetime import datetime

from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import ToolMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas import EvaluationDataset, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import Faithfulness, ResponseRelevancy

from graph import final_answer, run_query

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
EVAL_LLM_MODEL = os.getenv("EVAL_LLM_MODEL", "openai/gpt-4o-mini")
EVAL_EMBED_MODEL = os.getenv("EVAL_EMBED_MODEL", "openai/text-embedding-3-small")

SAMPLE_QUERIES = [
    "What is the average resale price of a 4 ROOM flat in BUKIT PANJANG?",
    "Which schools and MRT stations are near Tampines?",
    "What is the HDB Minimum Occupation Period (MOP) for resale flats?",
]


def extract_contexts(state: dict) -> list[str]:
    """All tool outputs produced during the run = the 'retrieved contexts'."""
    contexts = []
    for msg in state["messages"]:
        if isinstance(msg, ToolMessage) and msg.content and not str(msg.content).startswith("Error"):
            contexts.append(str(msg.content)[:6000])  # keep the judge prompt a sane size
    return contexts


async def collect_samples() -> list[dict]:
    samples = []
    for i, question in enumerate(SAMPLE_QUERIES, start=1):
        print(f"\n[{i}/{len(SAMPLE_QUERIES)}] {question}")
        state = await run_query(question, run_name=f"ragas-eval-{i}")
        answer = final_answer(state)
        contexts = extract_contexts(state)
        print(f"    answer chars={len(answer)}  contexts={len(contexts)}")
        samples.append({
            "user_input": question,
            "response": answer,
            "retrieved_contexts": contexts or ["(no tool context retrieved)"],
        })
    return samples


def main():
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise SystemExit("OPENROUTER_API_KEY is missing. Add it to your .env file.")

    samples = asyncio.run(collect_samples())
    dataset = EvaluationDataset.from_list(samples)

    evaluator_llm = LangchainLLMWrapper(
        ChatOpenAI(model=EVAL_LLM_MODEL, api_key=api_key, base_url=OPENROUTER_BASE_URL, temperature=0)
    )
    evaluator_embeddings = LangchainEmbeddingsWrapper(
        OpenAIEmbeddings(
            model=EVAL_EMBED_MODEL,
            api_key=api_key,
            base_url=OPENROUTER_BASE_URL,
            check_embedding_ctx_length=False,  # OpenRouter expects raw strings, not token ids
        )
    )

    print("\nScoring with Ragas...")
    result = evaluate(
        dataset=dataset,
        metrics=[Faithfulness(), ResponseRelevancy()],
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
    )

    df = result.to_pandas()
    print("\n=== RAGAS RESULTS ===")
    print(df.to_string(index=False))
    print("\nMean scores:")
    print(df.select_dtypes("number").mean().round(3).to_string())

    out = f"ragas_results_{datetime.now():%Y%m%d_%H%M%S}.csv"
    df.to_csv(out, index=False)
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()