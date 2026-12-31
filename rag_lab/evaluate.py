"""Optional RAGAS judge evaluation (legacy 0.3.x API used in the prior coursework).

Run only with synthetic or otherwise authorized data. This module calls an
external judge; retrieval-only metrics and unit tests do not.
"""
import argparse
import json
import math
import os
from pathlib import Path

def prepare_rows(run):
    rows = []
    for case in run["cases"]:
        if case.get("status") != "answered" or not case.get("reference"):
            continue
        rows.append({"user_input":case["question"], "response":case["answer"]["text"],
                     "retrieved_contexts":[c["text"] for c in case["contexts"]],
                     "reference":case["reference"]})
    return rows

def stress_rows():
    contexts=["Payments are processed weekly on Fridays.","Invoices require manager approval before payment is released."]
    return [
        {"user_input":"When are vendor payments processed?", "response":"Vendor payments are processed weekly on Fridays.", "retrieved_contexts":contexts, "reference":"Weekly on Fridays."},
        {"user_input":"When are vendor payments processed?", "response":"Vendor payments are processed weekly on Fridays and include a 2% early-payment discount.", "retrieved_contexts":contexts, "reference":"Weekly on Fridays."},
        {"user_input":"When are vendor payments processed?", "response":"Laptop battery life can improve when the laptop is kept cool.", "retrieved_contexts":contexts, "reference":"Weekly on Fridays."},
    ]

def finite_or_none(v):
    try:
        f=float(v)
        return f if math.isfinite(f) else None
    except (ValueError,TypeError):
        return None

def main():
    p=argparse.ArgumentParser(description="Evaluate generated answers with four RAGAS metrics.")
    p.add_argument("run",type=Path,nargs="?")
    p.add_argument("--stress",action="store_true",help="Run a fixed supported/unsupported/off-topic stress test.")
    p.add_argument("--model",default=os.getenv("GROQ_MODEL","openai/gpt-oss-20b"))
    p.add_argument("--output",type=Path,default=Path("outputs/ragas_scores.json"))
    a=p.parse_args()
    if (a.run is None)==(not a.stress):
        p.error("Provide one saved live run or --stress.")
    if not os.getenv("GROQ_API_KEY"):
        p.error("Set GROQ_API_KEY before running the judge.")
    if a.stress:
        rows=stress_rows()
        expected_count=len(rows)
    else:
        run=json.loads(a.run.read_text())
        rows=prepare_rows(run)
        expected_count=len(run["cases"])
    if not rows:
        p.error("No answered cases with reference answers to evaluate.")
    from datasets import Dataset
    from langchain_groq import ChatGroq
    from langchain_huggingface import HuggingFaceEmbeddings
    from ragas import evaluate
    from ragas.run_config import RunConfig
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.metrics import faithfulness, context_precision, context_recall, answer_relevancy

    # Small sequential batches to reduce API rate-limit pressure.
    llm=LangchainLLMWrapper(ChatGroq(model=a.model,temperature=0,timeout=60,max_retries=1))
    embeddings=LangchainEmbeddingsWrapper(HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2"))
    # Groq supports one completion per request
    answer_relevancy.strictness = 1

    metric_list = [
        faithfulness,
        context_precision,
        context_recall,
        answer_relevancy
    ]
    results=evaluate(dataset=Dataset.from_list(rows),metrics=metric_list,llm=llm,embeddings=embeddings,
                     run_config=RunConfig(max_workers=1,timeout=120,max_retries=2),raise_exceptions=False)
    records=results.to_pandas().to_dict(orient="records")
    names=[m.name for m in metric_list]
    scores=[]
    for i,record in enumerate(records):
        scores.append({"case":(["supported","unsupported_discount","off_topic"][i] if a.stress else i+1),
                       "scores":{n:finite_or_none(record.get(n)) for n in names}})
    summary={}
    for name in names:
        vals=[s["scores"][name] for s in scores if s["scores"][name] is not None]
        summary[name]={"mean":sum(vals)/len(vals) if vals else None,"scored":len(vals),"expected":expected_count}
    output={"judge_model":a.model,"stress_test":a.stress,"eligible":len(rows),"expected":expected_count,"summary":summary,"cases":scores}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")
    print(json.dumps(summary,indent=2))
    print("Saved",a.output)

if __name__=="__main__":
    main()
