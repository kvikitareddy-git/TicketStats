"""FastAPI endpoints for the support assistant, analytics and diagnostics."""
from functools import lru_cache
import json
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict
from .data import ROOT
from .diagnostics import diagnose
from .rag import Retriever, answer

app=FastAPI(title="Support Intelligence Lab",version="1.0.0",
            description="Advisory, synthetic-data demonstration. No production Red Hat data or automatic remediation.")

class Telemetry(BaseModel):
    model_config=ConfigDict(extra="forbid",allow_inf_nan=False)
    cpu_pct:float=Field(ge=0,le=100)
    memory_pct:float=Field(ge=0,le=100)
    disk_pct:float=Field(ge=0,le=100)
    dns_latency_ms:float=Field(ge=0)
    packet_loss_pct:float=Field(ge=0,le=100)
    image_pull_errors:float=Field(ge=0)
    automation_errors:float=Field(ge=0)
    restart_count:float=Field(ge=0)
    request_latency_ms:float=Field(ge=0)

class Question(BaseModel):
    model_config=ConfigDict(extra="forbid")
    question:str=Field(min_length=3,max_length=1000)

@lru_cache(maxsize=1)
def retriever():
    return Retriever()

@app.get("/")
def home():
    return {"name":"Support Intelligence Lab","docs":"/docs","health":"/health",
            "projects":["ticket analytics","incident diagnostics","knowledge retrieval"],"data":"synthetic"}

@app.get("/health")
def health():
    return {"status":"ok"}

@app.get("/analytics")
def analytics_metrics():
    path=ROOT/"reports"/"analytics"/"metrics.json"
    if not path.exists(): raise HTTPException(503,"Run python -m supportlab.analytics before serving.")
    return json.loads(path.read_text())

@app.post("/diagnose")
def predict(telemetry:Telemetry):
    try: return diagnose(telemetry.model_dump())
    except ValueError as exc: raise HTTPException(422,str(exc)) from exc

@app.post("/ask")
def ask(question:Question):
    return answer(question.question,retriever())

