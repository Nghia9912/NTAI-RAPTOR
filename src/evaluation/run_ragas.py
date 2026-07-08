import os
import json
import pandas as pd
from dotenv import load_dotenv
from datasets import Dataset

from ragas import evaluate
from ragas.metrics import (
    answer_relevancy,
    faithfulness,
    context_recall,
    context_precision,
)

# For custom LLM in Ragas if needed (Ollama/Groq)
# from ragas.llms import LangchainLLMWrapper
# from langchain_community.chat_models import ChatOllama

from src.retrieval.engine import get_query_engine

load_dotenv()

def run_evaluation(dataset_path: str = "data/golden_dataset.json"):
    print("Initializing RAG Pipeline...")
    query_engine = get_query_engine()

    print(f"Reading golden dataset from {dataset_path}...")
    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    questions = []
    ground_truths = []
    answers = []
    contexts = []

    print("Generating answers for evaluation...")
    for item in data:
        q = item["question"]
        gt = item["answer"]
        
        # Call RAG
        response = query_engine.query(q)
        
        questions.append(q)
        ground_truths.append([gt])
        answers.append(response.response)
        
        # Extract context used by RAG
        ctx = [node.node.text for node in response.source_nodes]
        contexts.append(ctx)

    # Convert to RAGAS format (HuggingFace Dataset)
    data_dict = {
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truths": ground_truths
    }
    dataset = Dataset.from_dict(data_dict)

    print("Starting evaluation with RAGAS...")
    # Note: Ragas uses OpenAI by default. To use local models you need to wrap with LangchainLLMWrapper and pass to evaluate.
    # In the baseline version, if there is no OpenAI API key, this will error out unless custom llm is configured for Ragas.
    # See Ragas documentation for local configuration details.
    
    result = evaluate(
        dataset,
        metrics=[
            context_precision,
            context_recall,
            faithfulness,
            answer_relevancy,
        ],
    )

    df = result.to_pandas()
    df.to_csv("data/evaluation_results.csv", index=False)
    print("Evaluation results saved at data/evaluation_results.csv")
    print(result)

if __name__ == "__main__":
    run_evaluation()
