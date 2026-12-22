"""Regression tests for data, analytics, ML, RAG, and the API."""
import json
import unittest
from unittest.mock import patch
import pandas as pd
from fastapi.testclient import TestClient
from supportlab.data import generate, FEATURES, ROOT
from supportlab.analytics import clean, analyze, ab_test
from supportlab.diagnostics import train, diagnose
from supportlab.rag import Retriever, answer, evaluate, llm_generate
from supportlab.api import app

class DataAnalyticsTests(unittest.TestCase):
    def test_reproducibility(self):
        a,b=generate(200,export=False); c,d=generate(200,export=False)
        pd.testing.assert_frame_equal(a,c); pd.testing.assert_frame_equal(b,d)
    def test_cleaning_and_stats(self):
        raw,_=generate(600,export=False)
        df=clean(raw)
        self.assertTrue(df.ticket_id.is_unique)
        self.assertTrue((df.resolution_hours>=0).all())
        self.assertFalse(df.resolution_hours.isna().any())
        metrics=analyze(raw,export=False)
        self.assertEqual(metrics["clean_rows"],len(df))
        self.assertLessEqual(metrics["ab_test"]["ci95_hours"][0],metrics["ab_test"]["difference_hours"])
    def test_ab_group_requirement(self):
        with self.assertRaises(ValueError):
            ab_test(pd.DataFrame({"group":["control"],"resolution_hours":[10]}))

class DiagnosticsTests(unittest.TestCase):
    def test_heldout_metrics(self):
        _,data=generate(600,export=False)
        m=train(data,export=False)
        self.assertEqual(m["test_rows"],150)
        self.assertIn(m["selected_model"],m["training_cv_macro_f1"])
        self.assertGreater(m["test_macro_f1"],.50)
    def test_predictions_and_validation(self):
        values=dict(zip(FEATURES,[45,95,30,20,0,0,0,7,200]))
        output=diagnose(values)
        self.assertIn("candidate_cause",output)
        self.assertTrue(0<=output["model_probability"]<=1)
        with self.assertRaises(ValueError): diagnose({**values,"cpu_pct":101})
        with self.assertRaises(ValueError): diagnose({"cpu_pct":5})

class RAGTests(unittest.TestCase):
    def test_retrieval_and_abstention(self):
        r=Retriever()
        out=answer("OOMKilled and memory limit exceeded",r)
        self.assertIn("[KB-002]",out["answer"])
        self.assertEqual(answer("chocolate cake recipe",r)["status"],"abstained")
        self.assertGreaterEqual(evaluate(export=False)["recall_at_3"],.8)
    def test_llm_request_and_citation_gate(self):
        class Response:
            def __init__(self,content): self.content=content
            def __enter__(self): return self
            def __exit__(self,*args): pass
            def read(self): return json.dumps({"choices":[{"message":{"content":self.content}}]}).encode()
        hits=Retriever().retrieve("OOMKilled memory exceeded")
        with patch("urllib.request.urlopen",return_value=Response("Inspect memory events [KB-002].")) as mock:
            text=llm_generate("OOMKilled",hits,"http://localhost:8000/v1","demo")
            self.assertIn("[KB-002]",text)
            payload=json.loads(mock.call_args.args[0].data)
            self.assertEqual(payload["messages"][0]["role"],"system")
        with patch("urllib.request.urlopen",return_value=Response("Unsupported [KB-999].")):
            with self.assertRaises(ValueError): llm_generate("OOMKilled",hits,"http://localhost:8000/v1","demo")
        with patch("urllib.request.urlopen",return_value=Response("QUESTION: OOMKilled\nKNOWLEDGE EXCERPTS: [KB-002]")):
            with self.assertRaises(ValueError): llm_generate("OOMKilled",hits,"http://localhost:8000/v1","demo")
        def failure(q,h): raise OSError("demo failure")
        self.assertEqual(answer("OOMKilled",generate_fn=failure)["mode"],"extractive")

class ApiTests(unittest.TestCase):
    def setUp(self): self.client=TestClient(app)
    def test_endpoints(self):
        self.assertEqual(self.client.get("/health").json(),{"status":"ok"})
        self.assertEqual(self.client.get("/analytics").status_code,200)
        r=self.client.post("/ask",json={"question":"ImagePullBackOff registry denied"})
        self.assertEqual(r.status_code,200)
        self.assertIn("[KB-004]",r.json()["answer"])
        self.assertEqual(self.client.post("/diagnose",json={"cpu_pct":110}).status_code,422)
        values=dict(zip(FEATURES,[45,72,97,25,0,0,0,1,200]))
        self.assertEqual(self.client.post("/diagnose",json=values).status_code,200)

if __name__=="__main__":
    unittest.main()
