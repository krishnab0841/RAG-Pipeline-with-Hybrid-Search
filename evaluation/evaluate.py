import json
import requests
import time
import argparse
from typing import List, Dict, Any

API_URL = "http://localhost:8000"

def load_dataset(filepath: str) -> List[Dict[str, Any]]:
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)

def run_evaluation(dataset: List[Dict[str, Any]], top_k: int = 5):
    total_queries = len(dataset)
    if total_queries == 0:
        print("Dataset is empty.")
        return

    metrics = {
        "retrieval_hits": 0,
        "mrr_sum": 0.0,
        "grounded_count": 0,
        "citation_verified_count": 0,
        "total_latency": 0.0,
        "failed_queries": 0
    }

    print(f"Starting evaluation of {total_queries} queries...")
    print("-" * 50)

    for idx, item in enumerate(dataset, 1):
        question = item.get("question")
        expected_source = item.get("expected_source")
        
        print(f"[{idx}/{total_queries}] Question: {question}")
        
        start_time = time.time()
        
        try:
            response = requests.post(f"{API_URL}/query", json={"question": question, "top_k": top_k}, timeout=120)
            response.raise_for_status()
            data = response.json()
            latency = time.time() - start_time
            metrics["total_latency"] += latency
            
            # Check retrieval accuracy
            citations = data.get("citations", [])
            retrieved_sources = [c.get("source_metadata", {}).get("document_name") for c in citations]
            
            # Did we retrieve the expected source?
            hit = False
            rank = 0
            for i, src in enumerate(retrieved_sources, 1):
                if src and expected_source and src.lower() == expected_source.lower():
                    hit = True
                    rank = i
                    break
            
            if hit:
                metrics["retrieval_hits"] += 1
                metrics["mrr_sum"] += 1.0 / rank
                print(f"  ✓ Found expected source '{expected_source}' at rank {rank}")
            else:
                print(f"  ✗ Expected source '{expected_source}' not in citations.")
                
            # Grounded & Verifications
            is_grounded = data.get("grounded", False)
            is_verified = data.get("citation_verified", False)
            
            if is_grounded:
                metrics["grounded_count"] += 1
            if is_verified:
                metrics["citation_verified_count"] += 1
                
            print(f"  Grounded: {is_grounded} | Verified: {is_verified} | Latency: {latency:.2f}s")
            
        except Exception as e:
            print(f"  ✗ Query failed: {e}")
            metrics["failed_queries"] += 1
            
        print("-" * 50)

    # Calculate final metrics
    successful_queries = total_queries - metrics["failed_queries"]
    
    if successful_queries > 0:
        recall = metrics["retrieval_hits"] / total_queries
        precision = metrics["retrieval_hits"] / (total_queries * top_k) # Very naive precision
        mrr = metrics["mrr_sum"] / total_queries
        grounded_rate = metrics["grounded_count"] / successful_queries
        citation_acc = metrics["citation_verified_count"] / successful_queries
        avg_latency = metrics["total_latency"] / successful_queries
    else:
        recall = precision = mrr = grounded_rate = citation_acc = avg_latency = 0.0

    print("\n" + "=" * 50)
    print("EVALUATION RESULTS")
    print("=" * 50)
    print(f"Total Queries:         {total_queries}")
    print(f"Successful Queries:    {successful_queries}")
    print(f"Failed Queries:        {metrics['failed_queries']}")
    print(f"Recall@K:              {recall:.2%}")
    # Precision@K in RAG is tricky; MRR and Recall are better.
    print(f"MRR:                   {mrr:.4f}")
    print(f"Grounded Rate:         {grounded_rate:.2%}")
    print(f"Citation Accuracy:     {citation_acc:.2%}")
    print(f"Average Latency:       {avg_latency:.2f}s")
    print("=" * 50)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate RAG Pipeline")
    parser.add_argument("--dataset", type=str, default="evaluation/dataset.json", help="Path to evaluation dataset")
    parser.add_argument("--top-k", type=int, default=5, help="Number of retrieved chunks")
    args = parser.parse_args()
    
    dataset = load_dataset(args.dataset)
    run_evaluation(dataset, top_k=args.top_k)
