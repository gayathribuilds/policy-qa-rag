"""
Evaluation Script for Company Policy Q&A RAG System
====================================================
A tiny eval script with 8 manually written question/expected-answer pairs.
Runs each question through the pipeline and checks whether the retrieved
chunks contain the expected information.

This isn't a formal eval framework — it's enough to say in an interview:
"I tested it against known Q&A pairs and it retrieved the correct source
in X/8 cases," which is a strong, honest, defensible answer.
"""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.rag_pipeline import answer_question


# Each test case: (question, expected_answer_keywords, expected_source)
# - question: the question to ask
# - expected_answer_keywords: words that SHOULD appear in the answer or retrieved chunks
# - expected_source: which document the answer should come from
EVAL_CASES = [
    {
        "question": "How many annual leave days do I get per year?",
        "expected_keywords": ["20 days"],
        "expected_source": "leave_policy.txt",
    },
    {
        "question": "How many sick leave days am I entitled to?",
        "expected_keywords": ["12 days", "sick"],
        "expected_source": "leave_policy.txt",
    },
    {
        "question": "What is the password policy at the company?",
        "expected_keywords": ["12 characters", "90 days", "multi-factor"],
        "expected_source": "it_equipment_policy.txt",
    },
    {
        "question": "Can I use my personal laptop for work?",
        "expected_keywords": ["approval", "MDM", "BYOD"],
        "expected_source": "it_equipment_policy.txt",
    },
    {
        "question": "How do I report harassment at the workplace?",
        "expected_keywords": ["zero tolerance", "report", "ethics hotline"],
        "expected_source": "code_of_conduct.txt",
    },
    {
        "question": "What is the maximum hotel reimbursement per night for domestic travel?",
        "expected_keywords": ["$200", "hotel", "domestic"],
        "expected_source": "reimbursement_policy.txt",
    },
    {
        "question": "How many parental leave days does a primary caregiver get?",
        "expected_keywords": ["16 weeks", "parental"],
        "expected_source": "leave_policy.txt",
    },
    {
        "question": "What happens if I submit an expense report late?",
        "expected_keywords": ["30 days", "denied"],
        "expected_source": "reimbursement_policy.txt",
    },
]


def evaluate_retrieval():
    """
    Run each test case through the pipeline.
    For each case, check:
    1. Did the retrieved chunks come from the expected source?
    2. Do the retrieved chunks contain the expected keywords?
    
    Print a summary of results.
    """
    print("=" * 60)
    print("EVALUATION: Testing RAG Pipeline with Known Q&A Pairs")
    print("=" * 60)
    
    correct_retrieval = 0
    correct_keywords = 0
    total = len(EVAL_CASES)
    
    for idx, test_case in enumerate(EVAL_CASES, 1):
        question = test_case["question"]
        expected_keywords = test_case["expected_keywords"]
        expected_source = test_case["expected_source"]
        
        print(f"\n--- Test Case {idx}/{total} ---")
        print(f"  Question: {question}")
        
        # Run through the full RAG pipeline
        result = answer_question(question)
        
        # Combine all retrieved chunk texts for keyword checking
        all_chunk_text = " ".join(
            chunk["text"].lower() for chunk in result["retrieved_chunks"]
        )
        
        # Check 1: Is the expected source among the retrieved chunks?
        source_match = expected_source in result["sources"]
        if source_match:
            correct_retrieval += 1
            print(f"  Source check: PASS (found {expected_source})")
        else:
            print(f"  Source check: FAIL (expected {expected_source}, got {result['sources']})")
        
        # Check 2: Do the retrieved chunks contain the expected keywords?
        keywords_found = []
        keywords_missing = []
        for keyword in expected_keywords:
            if keyword.lower() in all_chunk_text:
                keywords_found.append(keyword)
            else:
                keywords_missing.append(keyword)
        
        keywords_pass = len(keywords_missing) == 0
        if keywords_pass:
            correct_keywords += 1
            print(f"  Keywords check: PASS (found all: {keywords_found})")
        else:
            print(f"  Keywords check: PARTIAL")
            print(f"    Found: {keywords_found}")
            print(f"    Missing: {keywords_missing}")
    
    # Print summary
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(f"  Total test cases: {total}")
    print(f"  Correct source retrieved: {correct_retrieval}/{total}")
    print(f"  All keywords found: {correct_keywords}/{total}")
    print(f"  Source accuracy: {correct_retrieval/total*100:.1f}%")
    print(f"  Keyword accuracy: {correct_keywords/total*100:.1f}%")
    print("=" * 60)
    
    return {
        "total": total,
        "correct_retrieval": correct_retrieval,
        "correct_keywords": correct_keywords,
    }


if __name__ == "__main__":
    evaluate_retrieval()
