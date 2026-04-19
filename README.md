# aic-api

REST API wrapper for [NVIDIA AIConfigurator](https://github.com/ai-dynamo/aiconfigurator).  
Exposes all 8 modes as HTTP endpoints. Deployed on Render via Docker.

---

## Endpoints

| Method | Path | Wraps | Use case |
|--------|------|-------|----------|
| GET | `/health` | — | Health check (no auth) |
| GET | `/systems` | — | List valid systems, backends, quant modes |
| POST | `/support` | `cli_support` | Check model+hardware compatibility |
| POST | `/generate` | `cli_generate` | Quick naive config, no sweep |
| POST | `/query` | `cli_default` | Fast agg vs disagg comparison |
| POST | `/query/agg` | `cli_exp` | Full agg Pareto + quant + parallelism |
| POST | `/query/disagg` | `cli_exp` | Full disagg Pareto + heterogeneous P/D |
| POST | `/estimate` | `cli_estimate` | Single config → per-op latency + memory + tokens/day |

All endpoints except `/health` require:
```
Authorization: Bearer <AIC_API_KEY>
```

---

## Deploy to Render

### Step 1 — Create GitHub repo

```bash
# In your terminal, from the aic-api folder
git init
git add .
git commit -m "aic-api v2.0"

# Create private repo and push (requires GitHub CLI)
gh repo create aic-api --private --source=. --push

# OR manually:
# 1. Create repo at github.com/new  (name: aic-api, private)
# 2. git remote add origin https://github.com/YOUR_USERNAME/aic-api.git
# 3. git push -u origin main
```

### Step 2 — Deploy on Render

1. Go to [render.com](https://render.com) → **New** → **Web Service**
2. Connect your GitHub account if not already connected
3. Select the `aic-api` repo
4. Render auto-detects `render.yaml` — click **Apply**
5. On the service page → **Environment** tab:
   - `AIC_API_KEY` is auto-generated — **copy this value**, you'll need it
6. Click **Deploy** — first build takes ~5 min (clones AIC + pulls LFS data)

### Step 3 — Verify

```bash
# Replace with your actual Render URL
export AIC_URL=https://aic-api.onrender.com
export AIC_KEY=your_generated_key

# Health check (no auth needed)
curl $AIC_URL/health

# List systems
curl -H "Authorization: Bearer $AIC_KEY" $AIC_URL/systems
```

---

## Example requests

### Check support
```bash
curl -X POST $AIC_URL/support \
  -H "Authorization: Bearer $AIC_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model_path": "openai/gpt-oss-20b",
    "system": "h100_sxm",
    "backend": "vllm"
  }'
```

### Fast agg vs disagg query
```bash
curl -X POST $AIC_URL/query \
  -H "Authorization: Bearer $AIC_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model_path": "Qwen/Qwen3-32B-FP8",
    "total_gpus": 32,
    "system": "h200_sxm",
    "backend": "trtllm",
    "isl": 4000,
    "osl": 500,
    "ttft": 300,
    "tpot": 10
  }'
```

### Full disagg Pareto (with separate prefill/decode systems)
```bash
curl -X POST $AIC_URL/query/disagg \
  -H "Authorization: Bearer $AIC_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model_path": "openai/gpt-oss-20b",
    "total_gpus": 16,
    "prefill_system": "h100_sxm",
    "decode_system": "h100_sxm",
    "prefill_backend": "vllm",
    "prefill_database_mode": "HYBRID",
    "isl": 9000,
    "osl": 50,
    "ttft": 2000,
    "request_latency": 3000,
    "prefill_max_batch_size": 1,
    "decode_max_batch_size": 120
  }'
```

### Static estimate — answer "how many GPUs for 100M tokens/day?"
```bash
curl -X POST $AIC_URL/estimate \
  -H "Authorization: Bearer $AIC_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model_path": "openai/gpt-oss-20b",
    "system": "h100_sxm",
    "backend": "vllm",
    "isl": 4000,
    "osl": 500,
    "batch_size": 32,
    "tp_size": 4,
    "pp_size": 1
  }'
```

Response includes `performance.tokens_per_day` — total tokens this config
can serve in 24h. To find GPUs needed for 100M tokens/day:
```
gpus_needed = ceil(100_000_000 / tokens_per_day_per_gpu)
```

---

## Response shapes

### /estimate response
```json
{
  "performance": {
    "ttft_ms": 378.77,
    "tpot_ms": 14.04,
    "tokens_per_s": 2185.77,
    "tokens_per_s_gpu": 546.44,
    "tokens_per_s_user": 71.24,
    "request_latency_ms": 7382.9,
    "tokens_per_day": 188652416
  },
  "memory_gib": {
    "total": 16.89
  },
  "config": {
    "model_path": "Qwen/Qwen3-32B-FP8",
    "system": "h200_sxm",
    "tp_size": 4,
    "num_total_gpus": 4,
    "gemm_quant": "fp8_block"
  },
  "per_op_latency_ms": {
    "context": {
      "context_attention (scaled)": 11.54,
      "context_moe": 842.36,
      "context_proj_gemm": 6.36
    },
    "generation": {
      "generation_attention": 1.86,
      "generation_moe": 351.13
    }
  },
  "scheduling": {
    "num_mix_steps": 32,
    "num_genonly_steps": 468,
    "mix_step_latency_ms": 109.79,
    "genonly_step_latency_ms": 8.10
  }
}
```

### /query response
```json
{
  "summary": {
    "chosen_mode": "disagg",
    "speedup_over_other": 1.67,
    "best_throughput_tokens_s_gpu": 684.79,
    "best_ttft_ms": 295.71,
    "best_tpot_ms": 9.97,
    "best_request_latency_ms": 5270.24
  },
  "all_best_throughputs": { "agg": 410.2, "disagg": 684.79 },
  "configs": {
    "disagg": [ { "tokens/s/gpu": 684.79, "(p)workers": 4, ... } ],
    "agg":    [ { "tokens/s/gpu": 410.2,  "tp": 4, ... } ]
  },
  "pareto": {
    "disagg": [ { "tokens/s/gpu": 684.79, "ttft": 295.71, ... } ],
    "agg":    [ ... ]
  },
  "debug_log": "INFO enumerated prefill config: tp 4 pp 1..."
}
```

---

## Local dev

```bash
cd aic-api
python3 -m venv venv && source venv/bin/activate
pip install fastapi "uvicorn[standard]" pydantic
pip install /path/to/aiconfigurator   # your local clone

AIC_API_KEY=dev uvicorn main:app --reload --port 8000
# Swagger UI: http://localhost:8000/docs
```
