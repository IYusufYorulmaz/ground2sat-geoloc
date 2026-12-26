import time
import numpy as np
import torch
import torch.nn.functional as F
import faiss
from tqdm import tqdm
@torch.no_grad()
def extract_embeddings(model, loader, device):
    model.eval()
    grd_list, sat_list = [], []
    for grd, sat in tqdm(loader, desc="Embedding"):
        grd = grd.to(device, non_blocking=True)
        sat = sat.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            g_emb = F.normalize(model(grd), p=2, dim=1)
            s_emb = F.normalize(model(sat), p=2, dim=1)
        grd_list.append(g_emb.float().cpu().numpy())
        sat_list.append(s_emb.float().cpu().numpy())
    return np.vstack(grd_list), np.vstack(sat_list)
def evaluate_faiss(grd_embs, sat_embs):
    grd_embs = np.ascontiguousarray(grd_embs, dtype=np.float32)
    sat_embs = np.ascontiguousarray(sat_embs, dtype=np.float32)
    n, dim = sat_embs.shape
    top1_pct = max(1, int(np.ceil(n * 0.01)))
    index = faiss.IndexFlatIP(dim)
    index.add(sat_embs)
    t0 = time.perf_counter()
    _, indices = index.search(grd_embs, top1_pct)
    ms_per_query = (time.perf_counter() - t0) * 1000 / n
    gt = np.arange(n)[:, None]
    metrics = {}
    for name, k in [("R@1", 1), ("R@5", 5), ("R@10", 10), (f"R@1% (top-{top1_pct})", top1_pct)]:
        metrics[name] = (indices[:, :k] == gt).any(axis=1).mean() * 100
    metrics["FAISS ms/query"] = ms_per_query
    return metrics
