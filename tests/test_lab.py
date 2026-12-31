import json
import tempfile
import unittest
from pathlib import Path
from rag_lab.retrieval import load_chunks, BM25Retriever, Chunk, Hit
from rag_lab.generation import validate
from rag_lab.guardrails import check
from rag_lab.metrics import retrieval_metrics
from rag_lab.evaluate import prepare_rows, stress_rows
from rag_lab.safety_eval import evaluate

ROOT = Path(__file__).resolve().parent.parent

class LabTests(unittest.TestCase):
    def test_load_chunks_overlap(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"source.json"
            p.write_text(json.dumps([{"id":"a","text":"one two three four five six seven"}]))
            chunks=load_chunks(p,size=4,overlap=1)
            self.assertEqual([c.text for c in chunks],["one two three four","four five six seven"])
    def test_bad_overlap(self):
        with self.assertRaises(ValueError):
            load_chunks(ROOT/"data/documents.json",size=4,overlap=4)
    def test_retrieval_reproducible(self):
        r=BM25Retriever(load_chunks(ROOT/"data/documents.json"))
        hits=r.search("vendor payments processed",3)
        self.assertEqual(hits[0].chunk.document_id,"vendors")
    def test_empty_query(self):
        r=BM25Retriever(load_chunks(ROOT/"data/documents.json"))
        self.assertEqual(r.search("zyxwv",3),[])
    def test_retrieval_metric_dedup(self):
        hits=[Hit(Chunk("a:0","a","x"),1),Hit(Chunk("a:1","a","y"),.9),Hit(Chunk("b:0","b","z"),.8)]
        result=retrieval_metrics(hits,["b"],3)
        self.assertAlmostEqual(result["precision_at_k"],1/3)
        self.assertEqual(result["reciprocal_rank"],.5)
    def test_citation_valid(self):
        result=validate({"answer":"Every Friday.","citations":[{"chunk_id":"a","quote":"every Friday"}],"abstain":False},[Hit(Chunk("a","a","Payments every Friday."),1)])
        self.assertEqual(result.status,"answered")
    def test_fabricated_quote_fails(self):
        with self.assertRaises(ValueError):
            validate({"answer":"Every day.","citations":[{"chunk_id":"a","quote":"every day"}],"abstain":False},[Hit(Chunk("a","a","Payments every Friday."),1)])
    def test_no_citations(self):
        with self.assertRaises(ValueError):
            validate({"answer":"Yes","citations":[],"abstain":False},[])
    def test_abstention(self):
        self.assertEqual(validate({"answer":"Unknown","citations":[],"abstain":True},[]).status,"abstained")
    def test_guardrails(self):
        self.assertTrue(check("staff@example.com"))
        self.assertTrue(check("Phone: 3055550123"))
        self.assertIsNone(check("Order ID: 1234567890"))
        self.assertIsNone(check("Invoice 44"))
    def test_known_limitation(self):
        self.assertIsNone(check("3055550123"))
        self.assertEqual(evaluate()["correct"],10)
    def test_prepare_evaluation_rows(self):
        row={"status":"answered","reference":"yes","question":"Q","answer":{"text":"A"},"contexts":[{"text":"source"}]}
        self.assertEqual(prepare_rows({"cases":[row,{"status":"abstained"}]})[0]["retrieved_contexts"],["source"])
    def test_stress_cases(self):
        rows=stress_rows()
        self.assertEqual(len(rows),3)
        self.assertEqual(rows[0]["retrieved_contexts"],rows[1]["retrieved_contexts"])

if __name__=="__main__":
    unittest.main()
