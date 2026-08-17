# RAG Evaluation Framework

This directory contains tools to evaluate the performance of the RAG pipeline.

## Evaluation Dataset

The dataset is stored in `dataset.json`. It consists of a list of objects, each representing an evaluation query and its expected outcome.

### Adding Evaluation Questions

To add new evaluation questions, simply append a new object to `dataset.json`:

```json
{
  "question": "What is the policy for expense reimbursements?",
  "expected_source": "expense_policy_v2.pdf",
  "expected_page": 5,
  "expected_answer": "Employees must submit expense reports within 30 days of the transaction."
}
```

*   **`question`**: The query to ask the RAG system.
*   **`expected_source`**: The filename of the document that should be retrieved to answer this question.
*   **`expected_page`**: (Optional) The page number where the answer is located.
*   **`expected_answer`**: (Optional) The ideal answer for reference.

## Running the Evaluation

Ensure the backend API is running (`docker compose up` or locally on `http://localhost:8000`).
You must upload the documents referenced in `dataset.json` before running the evaluation.

Run the evaluation script from the project root:

```bash
python evaluation/evaluate.py --dataset evaluation/dataset.json --top-k 5
```

## Metrics Calculated

1.  **Recall@K**: The percentage of queries where the `expected_source` was found within the top `K` retrieved and cited chunks.
2.  **MRR (Mean Reciprocal Rank)**: Evaluates the ranking quality. If the expected source is the 1st citation, the score is 1. If 2nd, it's 1/2. If 3rd, 1/3, and so on. Higher is better.
3.  **Grounded Rate**: The percentage of successful queries where the LLM successfully generated an answer based on the provided context (i.e., did not say "I don't know").
4.  **Citation Accuracy**: The percentage of queries where the citation verification layer successfully verified that the citations match the retrieved chunks.
5.  **Average Latency**: Average time taken for a query to process end-to-end.
