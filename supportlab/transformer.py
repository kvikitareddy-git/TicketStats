"""Optional PyTorch NLP experiment: compact trainable Transformer ticket router."""
import json
import re
from collections import Counter
import numpy as np
import torch
from torch import nn
from sklearn.metrics import accuracy_score, f1_score
from .data import CAUSES, ROOT

# Distinct templates per class; hold out the final phrase entirely.
SUFFIXES=["observed today","reported by customer","during monitoring","after update","while validating","in lab environment"]
LABELS=sorted(CAUSES)
PAD="<pad>"; UNK="<unk>"
MAX_LEN=24

def tokenize(text):
    return re.findall(r"[a-z0-9]+",text.lower())

def samples():
    train=[]; test=[]
    for label in LABELS:
        _,templates=CAUSES[label]
        for i,t in enumerate(templates):
            for suffix in SUFFIXES:
                pair=(t+" "+suffix,LABELS.index(label))
                (test if i==len(templates)-1 else train).append(pair)
    return train,test

def build_vocab(rows):
    vocab={PAD:0,UNK:1}
    for word in sorted(Counter(w for text,_ in rows for w in tokenize(text))):
        vocab[word]=len(vocab)
    return vocab

def encode(rows,vocab):
    ids=[]; labels=[]
    for text,label in rows:
        tokens=[vocab.get(w,1) for w in tokenize(text)][:MAX_LEN]
        ids.append(tokens+[0]*(MAX_LEN-len(tokens))); labels.append(label)
    return torch.tensor(ids),torch.tensor(labels)

class TicketTransformer(nn.Module):
    """Token embeddings + position embeddings + self attention + masked pooling."""
    def __init__(self,vocab_size,d_model=48,num_labels=len(LABELS)):
        super().__init__()
        self.token=nn.Embedding(vocab_size,d_model,padding_idx=0)
        self.position=nn.Embedding(MAX_LEN,d_model)
        layer=nn.TransformerEncoderLayer(d_model=d_model,nhead=4,dim_feedforward=96,
                                         batch_first=True,dropout=.10,activation="gelu")
        self.encoder=nn.TransformerEncoder(layer,num_layers=2,enable_nested_tensor=False)
        self.output=nn.Linear(d_model,num_labels)
    def forward(self,ids):
        mask=ids.eq(0)
        x=self.token(ids)+self.position(torch.arange(ids.shape[1],device=ids.device))
        hidden=self.encoder(x,src_key_padding_mask=mask)
        pooled=(hidden*~mask.unsqueeze(-1)).sum(1)/(~mask).sum(1).clamp(min=1).unsqueeze(-1)
        return self.output(pooled)

def train(epochs=20,seed=42,export=True):
    torch.manual_seed(seed); torch.set_num_threads(2)
    train_rows,test_rows=samples()
    vocab=build_vocab(train_rows); x,y=encode(train_rows,vocab); xt,yt=encode(test_rows,vocab)
    net=TicketTransformer(len(vocab))
    opt=torch.optim.AdamW(net.parameters(),lr=.004)
    losses=[]
    for epoch in range(epochs):
        net.train(); order=torch.randperm(len(y)); running=0.
        for inds in order.split(24):
            opt.zero_grad(); loss=nn.functional.cross_entropy(net(x[inds]),y[inds]); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.0); opt.step(); running+=float(loss.detach())*len(inds)
        losses.append(running/len(y))
    net.eval()
    with torch.no_grad(): pred=net(xt).argmax(dim=1).numpy()
    metrics={"architecture":"2-layer transformer encoder, 4 attention heads","train_rows":len(y),
             "heldout_rows":len(yt),"train_loss_first":losses[0],"train_loss_last":losses[-1],
             "heldout_accuracy":float(accuracy_score(yt,pred)),"heldout_macro_f1":float(f1_score(yt,pred,average="macro",zero_division=0)),
             "heldout_template_policy":"One distinct issue phrase per label never appears in training. Vocab fit on training only.",
             "predictions":[{"text":text,"actual":LABELS[label],"predicted":LABELS[int(p)]} for (text,label),p in zip(test_rows,pred)]}
    if export:
        out=ROOT/"reports"/"diagnostics";out.mkdir(parents=True,exist_ok=True)
        (out/"transformer_metrics.json").write_text(json.dumps(metrics,indent=2))
    return metrics

if __name__=="__main__":
    print(json.dumps(train(),indent=2))
