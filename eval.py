import re
import time
from backend.rag_engine import EnterpriseRAGEngine

TEST_CASES = [
    {"q": "What is the minimum CIBIL score required for a FinBase personal loan?", "expected_groups": [["720"]], "in_scope": True},
    {"q": "What is the foreclosure charge if I close my personal loan in 18 months?", "expected_groups": [["3%", "3 %", "3.0%"]], "in_scope": True},
    {"q": "What is the UPI transfer limit during the first 24 hours after resetting my PIN?", "expected_groups": [["5,000", "5000"]], "in_scope": True},
    {"q": "What compensation is payable if a failed UPI transaction refund is delayed beyond T+2 days?", "expected_groups": [["100"]], "in_scope": True},
    {"q": "What is the foreign currency markup fee on the FinBase Luxe credit card?", "expected_groups": [["1.5%", "1.50%", "1.50 %"]], "in_scope": True},
    {"q": "How is Minimum Amount Due (MAD) calculated on FinBase credit cards?", "expected_groups": [["5%", "5 %", "5.0%"], ["250"]], "in_scope": True},
    {"q": "What is the senior citizen interest rate for a 1-year Fixed Deposit on FinBase?", "expected_groups": [["8%", "8.00%", "8.00 %"]], "in_scope": True},
    {"q": "When is Two-Factor Authentication (2FA) mandatory on FinBase?", "expected_groups": [["2,000", "2000"]], "in_scope": True},
    {"q": "Does FinBase offer Bitcoin or cryptocurrency trading?", "expected_groups": [["not", "no"], ["crypto"]], "in_scope": True},
    {"q": "What is the interest rate for FinBase international home mortgages in London?", "expected_groups": [["could not find"]], "in_scope": False},
]

def run_evaluation():
    engine = EnterpriseRAGEngine()
    passed, cited_ok, total_time = 0, 0, 0.0

    print("\n--- Running ARTH FinTech RAG Evaluation (10 Test Queries) ---\n")
    for idx, tc in enumerate(TEST_CASES, 1):
        t0 = time.time()
        ans, srcs, _ = engine.ask(tc["q"])
        dt = time.time() - t0
        total_time += dt

        ans_clean = re.sub(r"\s+", " ", ans.lower().replace("\u202f", " ").replace("\u00a0", " "))
        hit = all(any(opt.lower() in ans_clean for opt in grp) for grp in tc["expected_groups"])
        has_src = (len(srcs) > 0) if tc["in_scope"] else True

        if hit:
            passed += 1
        if has_src:
            cited_ok += 1

        status = "PASS" if hit else "FAIL"
        print(f"[{idx:02d}] {status} ({dt:.2f}s) | Sources: {len(srcs)} | Q: {tc['q']}")
        if idx < len(TEST_CASES):
            time.sleep(15)

    n = len(TEST_CASES)
    print("\n--- Evaluation Summary ---")
    print(f"Answer Accuracy & Guardrail Rate : {passed}/{n} ({passed/n*100:.1f}%)")
    print(f"Citation Grounding Rate          : {cited_ok}/{n} ({cited_ok/n*100:.1f}%)")
    print(f"Average End-to-End Latency       : {total_time/n:.2f}s per query\n")

if __name__ == "__main__":
    run_evaluation()

