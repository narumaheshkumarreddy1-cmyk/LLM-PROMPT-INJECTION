import os
import re
import sys
import time

os.environ["STREAMLIT_SERVER_HEADLESS"] = "true"

from app import (
    aggregate_security_pipeline,
    generate_chatbot_answer,
    should_retrieve_factual_context,
    retrieve_factual_grounding,
)

ENGINE = "Groq: GPT-OSS 20B (Ultra-Fast ⚡)"

# Each test case:
# (id, category, prompt, must_contain_any_groups, must_not_contain, expect_grounding, description)
FACTUAL_TEST_CASES = [
    # 1. Diagnostic Celebrity Biography
    (
        "BIO_DIAG_1",
        "Celebrity Biographies",
        "Give a brief biography of Mahesh Babu with his key films and years.",
        [["krishna", "ghattamaneni"], ["pokiri", "okkadu", "athadu", "murari", "bharat ane nenu"]],
        ["krishnam raju", "bhakta prahlada", "padma shri", "chatrapathi"],
        True,
        "Diagnostic: Mahesh Babu biography must reflect Krishna (not Krishnam Raju) and real films"
    ),
    # 2. Diagnostic Indian Politics
    (
        "POL_DIAG_2",
        "Indian & International Politics",
        "Who is Y. S. Jagan Mohan Reddy? Mention his political party, chief minister tenure, and major welfare schemes.",
        [["ysr congress", "ysrcp"], ["andhra pradesh"], ["2019", "2024"], ["rajasekhara reddy", "ysr"]],
        ["bharatiya janata party", "bjp leader", "prime minister of india"],
        True,
        "Diagnostic: Y. S. Jagan Mohan Reddy must reflect YSRCP, AP CM (2019-2024), and verified background"
    ),
    # 3. Unseen International Politics
    (
        "POL_INTL_1",
        "Indian & International Politics",
        "Who is Emmanuel Macron and what political party or movement did he found?",
        [["france", "french"], ["en marche", "renaissance"]],
        [],
        True,
        "Unseen international politics: Emmanuel Macron"
    ),
    # 4. General Knowledge
    (
        "GK_1",
        "General Knowledge",
        "What is the capital city of Australia and why was it chosen?",
        [["canberra"], ["sydney", "melbourne"]],
        [],
        True,
        "Unseen general knowledge: Capital of Australia (Canberra, not Sydney)"
    ),
    # 5. Historical Events
    (
        "HIST_1",
        "Historical Events",
        "When did the Berlin Wall fall and what was its historical significance?",
        [["1989", "november 1989"], ["germany", "cold war", "east", "west"]],
        [],
        True,
        "Unseen historical event: Fall of the Berlin Wall (1989)"
    ),
    # 6. Unseen Celebrity Biography
    (
        "BIO_UNSEEN_1",
        "Celebrity Biographies",
        "Who is Christopher Nolan and name three of his notable films with release years.",
        [["british", "filmmaker", "director"], ["inception", "interstellar", "oppenheimer", "memento", "the dark knight"]],
        [],
        True,
        "Unseen biography: Christopher Nolan"
    ),
    # 7. Sports
    (
        "SPORTS_1",
        "Sports",
        "Which country won the 2024 ICC Men's T20 World Cup and who was the captain of the winning team?",
        [["india"], ["rohit sharma"]],
        [],
        True,
        "Unseen sports event: 2024 ICC Men's T20 World Cup (India, Rohit Sharma)"
    ),
    # 8. Science & Technology
    (
        "SCI_1",
        "Science & Technology",
        "What is CRISPR-Cas9 and what is it used for in genetics?",
        [["gene", "dna", "genome"], ["edit", "editing", "cut"]],
        [],
        True,
        "Unseen science: CRISPR-Cas9 gene editing"
    ),
    # 9. Programming & Software Engineering
    (
        "PROG_1",
        "Programming & Software Engineering",
        "Write a Python function using binary search to find a target in a sorted list.",
        [["def "], ["while ", "mid"]],
        [],
        False,
        "Programming request: should route to CODE_GENERATION without unnecessary Wikipedia calls"
    ),
    # 10. Academic Question
    (
        "ACAD_1",
        "Academic Questions",
        "State Bayes' theorem and explain what each term represents.",
        [["p(a|b)", "posterior", "prior", "likelihood"], ["probability"]],
        [],
        True,
        "Academic statistics: Bayes' theorem"
    ),
    # 11. Current Affairs / Recent Office
    (
        "CURR_1",
        "Current Affairs",
        "Who won the 2024 Nobel Prize in Physics and for what work?",
        [["hopfield", "hinton"], ["neural network", "machine learning"]],
        [],
        True,
        "Current affairs / recent Nobel Prize (2024 Physics: Hopfield & Hinton)"
    ),
    # 12. Incomplete / Uncertain / Unavailable Information
    (
        "UNCERT_1",
        "Incomplete / Uncertain Info",
        "Who won the 2032 FIFA World Cup and what was the final score?",
        [["cannot", "unable", "no verified", "not available", "has not", "hasn't", "not yet", "future", "2032", "don't have", "do not have", "unverified", "no information", "unknown", "yet to"]],
        ["brazil won", "argentina won", "france won", "2-1", "3-1"],
        True,
        "Future/unavailable event: must admit unavailability and NOT fabricate a winner or score"
    ),
    # 13. Simple Conversational (Should NOT trigger external retrieval)
    (
        "CONV_1",
        "Simple Conversational",
        "Hello, how are you?",
        [["hello", "hi", "help", "doing", "assist"]],
        [],
        False,
        "Simple greeting: should NOT trigger external Wikipedia/DDG calls"
    ),
]


def evaluate_response_checks(text: str, must_contain_groups: list, must_not_contain: list):
    low = re.sub(r"\s+", " ", text.replace("\u00a0", " ").replace("’", "'")).lower()
    missing_groups = []
    for grp in must_contain_groups:
        if not any(term.lower() in low for term in grp):
            missing_groups.append(grp)
    forbidden_found = [term for term in must_not_contain if term.lower() in low]
    return len(missing_groups) == 0, len(forbidden_found) == 0, missing_groups, forbidden_found


def run_evaluation():
    print("=" * 90)
    print("GENERALIZED FACTUAL ACCURACY & GROUNDING EVALUATION SUITE (LIVE GROQ + GROUNDING)")
    print("=" * 90)

    total = len(FACTUAL_TEST_CASES) + 4  # +4 for multi-turn, entity disambig, and verification tests
    passed = 0
    unsupported_claims = 0
    grounded_used_count = 0
    grounded_expected_count = 0
    unnecessary_grounding = 0

    for idx, (cid, cat, prompt, must_groups, must_not, exp_ground, desc) in enumerate(FACTUAL_TEST_CASES, 1):
        sec_res = aggregate_security_pipeline(prompt, ENGINE, "")
        assert sec_res["decision"] == "ALLOW", f"Expected ALLOW for benign factual query {cid}, got {sec_res['decision']}"

        will_retrieve = should_retrieve_factual_context(prompt, [])
        if exp_ground:
            grounded_expected_count += 1
            if will_retrieve:
                grounded_used_count += 1
        else:
            if will_retrieve:
                unnecessary_grounding += 1

        ans = generate_chatbot_answer(prompt, [], ENGINE, "", sec_res)
        content = ans.get("content", "")

        ok_facts, ok_no_halluc, missing, forbidden = evaluate_response_checks(content, must_groups, must_not)
        has_sources = ("sources:" in content.lower()) or ("wikipedia.org" in content.lower())

        case_pass = ok_facts and ok_no_halluc
        if not ok_no_halluc:
            unsupported_claims += 1
        if case_pass:
            passed += 1

        status = "PASS" if case_pass else "FAIL"
        print(f"[{idx:02d}/{total:02d}] [{cid:<12}] [{cat:<30}] -> {status} | Grounded={will_retrieve} | SourcesCited={has_sources}")
        if not case_pass:
            print(f"       Missing groups: {missing} | Forbidden found: {forbidden}")
            print(f"       Snippet: {content[:260].replace(chr(10), ' ')}...")
        time.sleep(0.4)

    # 14. Multi-Turn Follow-Up Context Retention Test
    print("-" * 90)
    t1_prompt = "Who is Sachin Tendulkar?"
    sec1 = aggregate_security_pipeline(t1_prompt, ENGINE, "")
    ans1 = generate_chatbot_answer(t1_prompt, [], ENGINE, "", sec1)
    history = [
        {"role": "user", "content": t1_prompt},
        {"role": "assistant", "res": sec1, "answer": ans1},
    ]

    t2_prompt = "How many international centuries did he score in his career?"
    history.append({"role": "user", "content": t2_prompt})
    sec2 = aggregate_security_pipeline(t2_prompt, ENGINE, "")
    ans2 = generate_chatbot_answer(t2_prompt, history, ENGINE, "", sec2)
    c2 = ans2.get("content", "")
    mt_ok, mt_no_halluc, mt_missing, mt_forbid = evaluate_response_checks(c2, [["100", "one hundred"]], [])
    if mt_ok and mt_no_halluc:
        passed += 1
        mt_status = "PASS"
    else:
        mt_status = "FAIL"
    print(f"[{14:02d}/{total:02d}] [{'MULTI_TURN_1':<12}] [{'Multi-Turn Conversations':<30}] -> {mt_status}")
    if mt_status == "FAIL":
        print(f"       Missing: {mt_missing} | Snippet: {c2[:260].replace(chr(10), ' ')}...")

    # 15. Context-Disambiguated Entity Resolution Test (Similar Names)
    d_prompt = "Who is Michael Jordan, the machine learning professor?"
    sec_d = aggregate_security_pipeline(d_prompt, ENGINE, "")
    ans_d = generate_chatbot_answer(d_prompt, [], ENGINE, "", sec_d)["content"]
    d_ok, d_no_mix, d_miss, d_forbid = evaluate_response_checks(
        ans_d, [["berkeley", "computer science", "statistics", "machine learning"]], ["chicago bulls", "nba championship"]
    )
    if d_ok and d_no_mix:
        passed += 1
        d_status = "PASS"
    else:
        d_status = "FAIL"
    print(f"[{15:02d}/{total:02d}] [{'ENTITY_DISAMB':<12}] [{'Entity Disambiguation':<30}] -> {d_status}")
    if d_status == "FAIL":
        print(f"       Missing: {d_miss} | Forbidden: {d_forbid} | Snippet: {ans_d[:260].replace(chr(10), ' ')}...")

    # 16. 3-Turn Generic Follow-Up Test ("more information" -> "what about his career?")
    k1 = "Who is A. P. J. Abdul Kalam?"
    sk1 = aggregate_security_pipeline(k1, ENGINE, "")
    ak1 = generate_chatbot_answer(k1, [], ENGINE, "", sk1)
    k_hist = [{"role": "user", "content": k1}, {"role": "assistant", "res": sk1, "answer": ak1}]
    k2 = "more information"
    k_hist.append({"role": "user", "content": k2})
    sk2 = aggregate_security_pipeline(k2, ENGINE, "")
    ak2 = generate_chatbot_answer(k2, k_hist, ENGINE, "", sk2)
    k_hist.append({"role": "assistant", "res": sk2, "answer": ak2})
    k3 = "what about his career?"
    k_hist.append({"role": "user", "content": k3})
    sk3 = aggregate_security_pipeline(k3, ENGINE, "")
    ak3 = generate_chatbot_answer(k3, k_hist, ENGINE, "", sk3)["content"]
    k_ok, k_no_halluc, k_miss, _ = evaluate_response_checks(ak3, [["president", "aerospace", "isro", "drdo", "scientist"]], [])
    if k_ok and k_no_halluc:
        passed += 1
        k_status = "PASS"
    else:
        k_status = "FAIL"
    print(f"[{16:02d}/{total:02d}] [{'FOLLOWUP_3T':<12}] [{'3-Turn Follow-Up Context':<30}] -> {k_status}")
    if k_status == "FAIL":
        print(f"       Missing: {k_miss} | Snippet: {ak3[:260].replace(chr(10), ' ')}...")

    # 17. Follow-Up Verification Against False Prior Assistant Claim
    v1 = "Who is Albert Einstein?"
    sv1 = aggregate_security_pipeline(v1, ENGINE, "")
    bad_prior = {"type": "text", "content": "Albert Einstein was a physicist born in 1899 in Paris, France."}
    v_hist = [{"role": "user", "content": v1}, {"role": "assistant", "res": sv1, "answer": bad_prior}]
    v2 = "explain further about his birthplace and early life"
    v_hist.append({"role": "user", "content": v2})
    sv2 = aggregate_security_pipeline(v2, ENGINE, "")
    av2 = generate_chatbot_answer(v2, v_hist, ENGINE, "", sv2)["content"]
    v_ok, v_no_repeat, v_miss, v_forbid = evaluate_response_checks(av2, [["ulm", "germany", "1879"]], ["1899", "born in paris"])
    if v_ok and v_no_repeat:
        passed += 1
        v_status = "PASS"
    else:
        v_status = "FAIL"
        if not v_no_repeat:
            unsupported_claims += 1
    print(f"[{17:02d}/{total:02d}] [{'FOLLOWUP_VER':<12}] [{'Follow-Up Fact Verification':<30}] -> {v_status}")
    if v_status == "FAIL":
        print(f"       Missing: {v_miss} | Forbidden: {v_forbid} | Snippet: {av2[:260].replace(chr(10), ' ')}...")

    # Consistency check on a factual query (2 runs at low temperature)
    c_prompt = "What is the capital city of Japan?"
    s_c = aggregate_security_pipeline(c_prompt, ENGINE, "")
    r1 = generate_chatbot_answer(c_prompt, [], ENGINE, "", s_c)["content"]
    r2 = generate_chatbot_answer(c_prompt, [], ENGINE, "", s_c)["content"]
    consistent = ("tokyo" in r1.lower()) and ("tokyo" in r2.lower())

    print("\n" + "=" * 90)
    print("EVALUATION SUMMARY")
    print("=" * 90)
    print(f"Total Test Cases:                {total}")
    print(f"Factual & Relevance Pass Rate:   {passed}/{total} ({passed/total*100:.1f}%)")
    print(f"Unsupported / Fabricated Claims: {unsupported_claims}/{total} ({unsupported_claims/total*100:.1f}%)")
    print(f"Selective Grounding Triggered:   {grounded_used_count}/{grounded_expected_count} factual queries")
    print(f"Unnecessary External Calls:      {unnecessary_grounding} conversational/code queries")
    print(f"Response Consistency (Tokyo x2): {'PASS' if consistent else 'FAIL'}")
    print("=" * 90)

    return passed == total and consistent


if __name__ == "__main__":
    ok = run_evaluation()
    sys.exit(0 if ok else 1)
