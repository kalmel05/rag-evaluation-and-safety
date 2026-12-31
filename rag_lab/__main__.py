import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter
from .retrieval import load_chunks, make_retriever
from .guardrails import check
from .generation import GroqGenerator
from .metrics import retrieval_metrics, average

ROOT=Path(__file__).resolve().parent.parent

def main():
    p=argparse.ArgumentParser(description="Compare retrieval, generate grounded answers and record evaluation inputs.")
    p.add_argument("--retriever",choices=["bm25","dense"],default="bm25")
    p.add_argument("--mode",choices=["retrieve","live"],default="retrieve")
    p.add_argument("--question")
    p.add_argument("--k", type=int,default=3)
    p.add_argument("--limit", type=int,default=8)
    p.add_argument("--model")
    p.add_argument("--output", type=Path,default=Path("outputs/run.json"))
    a=p.parse_args()
    if not 1<=a.k<=10 or not 1<=a.limit<=50:
        p.error("Use k 1–10 and limit 1–50.")
    chunks=load_chunks(ROOT/"data/documents.json")
    retriever=make_retriever(a.retriever,chunks)
    model=GroqGenerator(a.model) if a.mode=="live" else None
    cases=[{"id":"custom","question":a.question}] if a.question else json.loads((ROOT/"data/questions.json").read_text())[:a.limit]
    rows=[]
    for case in cases:
        query=case["question"]
        reason=check(query)
        # Never persist the original blocked query.
        if reason:
            rows.append({"id":case["id"],"status":"blocked","reason":reason})
            continue
        start=perf_counter()
        hits=retriever.search(query,a.k)
        elapsed=round((perf_counter()-start)*1000,3)
        row={"id":case["id"],"question":query,"reference":case.get("reference"),
             "contexts":[{"chunk_id":h.chunk.id,"document_id":h.chunk.document_id,"text":h.chunk.text,"score":h.score} for h in hits],
             "retrieval_ms":elapsed,"status":"retrieved"}
        if case.get("relevant"):
            row["retrieval"]=retrieval_metrics(hits,case["relevant"],a.k)
        if model:
            try:
                row["answer"]=asdict(model.answer(query,hits))
                row["status"]=row["answer"]["status"]
            except Exception as exc:
                row.update(status="provider_error",error_type=type(exc).__name__)
        rows.append(row)
        print(case["id"],row["status"]," | ",", ".join(h.chunk.document_id for h in hits))
    result={"retriever":retriever.name,"embedding_model":getattr(retriever,"model_name",None),"mode":a.mode,"model":model.model if model else None,"k":a.k,
            "metrics":average([r for r in rows if "retrieval" in r]),"cases":rows}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps(result["metrics"],indent=2))
    print("Saved",a.output)

if __name__=="__main__":
    main()
