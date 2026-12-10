"""用 GTE-ModernColBERT 编码 47,820 页（切段→编码→按页合并 token 向量）。

输出：
  ledger/work/colbert_vecs.f16   连续 fp16 [总token, 128]
  ledger/work/colbert_meta.jsonl 每页 {"doc_id","report","page","start","n"}
"""
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path("ledger")
WORK = ROOT / "work"
CHARS = 1000          # 每段约 250 token（ColBERT 单段上限 299）
BATCH = 64


def main():
    from pylate import models

    pages = [json.loads(l) for l in (WORK / "pages.jsonl").open(encoding="utf-8")]
    import os
    pages = pages[:int(os.environ.get("LIMIT", len(pages)))]
    print(f"页 {len(pages)}", flush=True)
    model = models.ColBERT(model_name_or_path="lightonai/GTE-ModernColBERT-v1", device="cuda")

    vec_path = WORK / "colbert_vecs.f16"
    meta_path = WORK / "colbert_meta.jsonl"
    t0 = time.time()
    total_tok = 0
    n_chunk = 0
    with vec_path.open("wb") as fv, meta_path.open("w", encoding="utf-8") as fm:
        buf_texts, buf_pages = [], []

        def flush():
            nonlocal total_tok, n_chunk
            if not buf_texts:
                return
            embs = model.encode(buf_texts, is_query=False, batch_size=BATCH,
                                show_progress_bar=False)
            i = 0
            for doc in buf_pages:
                start = total_tok
                for _ in range(doc["n_chunks"]):
                    a = np.asarray(embs[i], dtype=np.float16)
                    i += 1
                    fv.write(a.tobytes())
                    total_tok += a.shape[0]
                    n_chunk += 1
                fm.write(json.dumps({"doc_id": doc["doc_id"], "report": doc["report"],
                                     "page": doc["page"], "start": start,
                                     "n": total_tok - start}, ensure_ascii=False) + "\n")
            buf_texts.clear()
            buf_pages.clear()
            fm.flush()
            fv.flush()

        for k, p in enumerate(pages):
            text = p["text"] or " "
            chunks = [text[i:i + CHARS] for i in range(0, len(text), CHARS)] or [" "]
            buf_texts.extend(chunks)
            buf_pages.append({"doc_id": p["doc_id"], "report": p["report"],
                              "page": p["page"], "n_chunks": len(chunks)})
            if len(buf_texts) >= BATCH * 2:
                flush()
            if (k + 1) % 2000 == 0:
                el = time.time() - t0
                print(f"  {k+1}/{len(pages)}｜{n_chunk} 段｜{total_tok/1e6:.1f}M token"
                      f"｜{el/60:.1f} min", flush=True)
        flush()

    size = vec_path.stat().st_size / 1e9
    print(f"完成：{total_tok:,} token｜{size:.2f} GB｜{(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
