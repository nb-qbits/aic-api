import os
import math
import contextlib
import io
from typing import Optional, List
from fastapi import FastAPI, HTTPException, Security, Depends
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd

# ── Auth ──────────────────────────────────────────────────────────────────────
API_KEY = os.environ.get("AIC_API_KEY", "changeme")
bearer  = HTTPBearer()

def verify_token(creds: HTTPAuthorizationCredentials = Security(bearer)):
    if creds.credentials != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return creds.credentials

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="AIConfigurator API",
    description="REST wrapper for NVIDIA ai-dynamo/aiconfigurator — all modes",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Serialization helpers ─────────────────────────────────────────────────────
def clean(val):
    """Convert NaN/Inf/numpy scalars to JSON-safe Python types."""
    if val is None:
        return None
    if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
        return None
    if hasattr(val, "item"):  # numpy scalar
        val = val.item()
    return val

def clean_dict(d: dict) -> dict:
    return {k: clean(v) for k, v in d.items()}

def df_to_records(df: pd.DataFrame, max_rows: int = 5) -> list:
    if df is None or df.empty:
        return []
    return [clean_dict(row) for row in df.head(max_rows).to_dict(orient="records")]

def pareto_slim(df: pd.DataFrame) -> list:
    if df is None or df.empty:
        return []
    want = ["tokens/s/gpu", "tokens/s/user", "ttft", "tpot", "request_latency", "num_total_gpus"]
    cols = [c for c in want if c in df.columns]
    return [clean_dict(row) for row in df[cols].to_dict(orient="records")]

def capture_stdout(fn, **kwargs):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        result = fn(**kwargs)
    return result, buf.getvalue()

def serialize_cli_result(result, top_n: int = 5) -> dict:
    chosen   = result.chosen_exp
    best_tp  = result.best_throughputs
    best_lat = result.best_latencies

    speedup = None
    other   = "disagg" if chosen == "agg" else "agg"
    tp_w    = best_tp.get(chosen)
    tp_l    = best_tp.get(other)
    if tp_w and tp_l and float(tp_l) > 0:
        speedup = round(float(tp_w) / float(tp_l), 2)

    configs_out = {k: df_to_records(df, top_n) for k, df in result.best_configs.items()}
    pareto_out  = {k: pareto_slim(df) for k, df in (result.pareto_fronts or {}).items()}

    return {
        "summary": {
            "chosen_mode":                  chosen,
            "speedup_over_other":           speedup,
            "best_throughput_tokens_s_gpu": clean(tp_w),
            "best_ttft_ms":                 clean(best_lat.get(chosen, {}).get("ttft")),
            "best_tpot_ms":                 clean(best_lat.get(chosen, {}).get("tpot")),
            "best_request_latency_ms":      clean(best_lat.get(chosen, {}).get("request_latency")),
        },
        "all_best_throughputs": {k: clean(v) for k, v in best_tp.items()},
        "all_best_latencies": {
            mode: {k2: clean(v2) for k2, v2 in lat.items()}
            for mode, lat in best_lat.items()
        },
        "configs": configs_out,
        "pareto":  pareto_out,
    }

# ═════════════════════════════════════════════════════════════════════════════
# Request models
# ═════════════════════════════════════════════════════════════════════════════

class SupportRequest(BaseModel):
    model_path: str
    system:     str
    backend:    Optional[str] = "trtllm"

class GenerateRequest(BaseModel):
    model_path: str
    total_gpus: int
    system:     str
    backend:    Optional[str] = "trtllm"

class QueryRequest(BaseModel):
    model_path:      str
    total_gpus:      int
    system:          str
    backend:         Optional[str]   = "trtllm"
    isl:             Optional[int]   = 4000
    osl:             Optional[int]   = 1000
    ttft:            Optional[float] = None
    tpot:            Optional[float] = None
    prefix:          Optional[int]   = 0
    request_latency: Optional[float] = None
    database_mode:   Optional[str]   = "SILICON"
    top_n:           Optional[int]   = 5

class AggQueryRequest(BaseModel):
    model_path:         str
    total_gpus:         int
    system:             str
    backend:            Optional[str]   = "trtllm"
    backend_version:    Optional[str]   = None
    database_mode:      Optional[str]   = "SILICON"
    isl:                Optional[int]   = 4000
    osl:                Optional[int]   = 1000
    ttft:               Optional[float] = None
    tpot:               Optional[float] = None
    prefix:             Optional[int]   = 0
    request_latency:    Optional[float] = None
    nextn:              Optional[int]   = 0
    nextn_accept_rates: Optional[str]   = "0.85,0.3,0,0,0,0,0"
    enable_wideep:      Optional[bool]  = False
    enable_eplb:        Optional[bool]  = False
    gemm_quant_mode:    Optional[str]   = None
    kvcache_quant_mode: Optional[str]   = None
    fmha_quant_mode:    Optional[str]   = None
    moe_quant_mode:     Optional[str]   = None
    tp_list:            Optional[str]   = None   # e.g. "1,2,4,8"
    pp_list:            Optional[str]   = None
    dp_list:            Optional[str]   = None
    top_n:              Optional[int]   = 5

class DisaggQueryRequest(BaseModel):
    model_path:              str
    total_gpus:              int
    prefill_system:          str
    prefill_backend:         Optional[str]   = "trtllm"
    prefill_backend_version: Optional[str]   = None
    prefill_database_mode:   Optional[str]   = "SILICON"
    decode_system:           Optional[str]   = None   # defaults to prefill_system
    decode_backend:          Optional[str]   = None
    decode_backend_version:  Optional[str]   = None
    decode_database_mode:    Optional[str]   = None
    isl:                     Optional[int]   = 4000
    osl:                     Optional[int]   = 1000
    ttft:                    Optional[float] = None
    tpot:                    Optional[float] = None
    prefix:                  Optional[int]   = 0
    request_latency:         Optional[float] = None
    nextn:                   Optional[int]   = 0
    nextn_accept_rates:      Optional[str]   = "0.85,0.3,0,0,0,0,0"
    enable_wideep:           Optional[bool]  = False
    enable_eplb:             Optional[bool]  = False
    prefill_gemm_quant:      Optional[str]   = None
    prefill_kvcache_quant:   Optional[str]   = None
    prefill_fmha_quant:      Optional[str]   = None
    prefill_moe_quant:       Optional[str]   = None
    decode_gemm_quant:       Optional[str]   = None
    decode_kvcache_quant:    Optional[str]   = None
    decode_fmha_quant:       Optional[str]   = None
    decode_moe_quant:        Optional[str]   = None
    # Advanced search space constraints
    num_gpu_list:            Optional[str]   = None   # e.g. "8,16"
    max_num_gpu:             Optional[int]   = 0
    prefill_max_num_worker:  Optional[int]   = 32
    decode_max_num_worker:   Optional[int]   = 32
    prefill_max_batch_size:  Optional[int]   = 1
    decode_max_batch_size:   Optional[int]   = 512
    top_n:                   Optional[int]   = 5

class EstimateRequest(BaseModel):
    model_path:               str
    system:                   str
    mode:                     Optional[str]   = "agg"
    backend:                  Optional[str]   = "trtllm"
    backend_version:          Optional[str]   = None
    database_mode:            Optional[str]   = "SILICON"
    isl:                      Optional[int]   = 4000
    osl:                      Optional[int]   = 1000
    batch_size:               Optional[int]   = 32
    tp_size:                  Optional[int]   = 1
    pp_size:                  Optional[int]   = 1
    dp_size:                  Optional[int]   = 1
    moe_tp_size:              Optional[int]   = None
    moe_ep_size:              Optional[int]   = None
    gemm_quant_mode:          Optional[str]   = None
    kvcache_quant_mode:       Optional[str]   = None
    fmha_quant_mode:          Optional[str]   = None
    moe_quant_mode:           Optional[str]   = None
    comm_quant_mode:          Optional[str]   = None
    # Disagg-specific
    decode_system:            Optional[str]   = None
    prefill_tp_size:          Optional[int]   = None
    prefill_pp_size:          Optional[int]   = None
    prefill_dp_size:          Optional[int]   = None
    prefill_moe_tp_size:      Optional[int]   = None
    prefill_moe_ep_size:      Optional[int]   = None
    prefill_batch_size:       Optional[int]   = None
    prefill_num_workers:      Optional[int]   = None
    decode_tp_size:           Optional[int]   = None
    decode_pp_size:           Optional[int]   = None
    decode_dp_size:           Optional[int]   = None
    decode_moe_tp_size:       Optional[int]   = None
    decode_moe_ep_size:       Optional[int]   = None
    decode_batch_size:        Optional[int]   = None
    decode_num_workers:       Optional[int]   = None
    free_gpu_memory_fraction: Optional[float] = None
    max_seq_len:              Optional[int]   = None

# ═════════════════════════════════════════════════════════════════════════════
# Routes
# ═════════════════════════════════════════════════════════════════════════════

@app.get("/health")
def health():
    return {"status": "ok", "version": "2.0.0"}


@app.get("/systems")
def list_systems(_: str = Depends(verify_token)):
    return {
        "systems":        ["h100_sxm", "h200_sxm", "b200_sxm", "gb200", "a100_sxm", "l40s"],
        "backends":       ["trtllm", "vllm", "sglang"],
        "database_modes": ["SILICON", "HYBRID", "EMPIRICAL", "SOL"],
        "quant_modes": {
            "gemm":    ["fp8", "fp8_block", "float16", "nvfp4", "mxfp4"],
            "kvcache": ["fp8", "int8", "float16"],
            "fmha":    ["fp8", "float16"],
            "moe":     ["fp8", "fp8_block", "w4afp8", "float16"],
            "comm":    ["half"],
        },
    }


@app.post("/support")
def support(req: SupportRequest, _: str = Depends(verify_token)):
    """Check if model+hardware is supported for agg and/or disagg."""
    try:
        from aiconfigurator.cli import cli_support
        r = cli_support(model_path=req.model_path, system=req.system, backend=req.backend)
        return {
            "model_path":         req.model_path,
            "system":             req.system,
            "backend":            req.backend,
            "agg_supported":      r.agg_supported,
            "disagg_supported":   r.disagg_supported,
            "exact_match":        r.exact_match,
            "agg_pass_count":     r.agg_pass_count,
            "agg_total_count":    r.agg_total_count,
            "disagg_pass_count":  r.disagg_pass_count,
            "disagg_total_count": r.disagg_total_count,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/generate")
def generate(req: GenerateRequest, _: str = Depends(verify_token)):
    """Quick naive config — smallest TP that fits model in memory, no sweep."""
    try:
        from aiconfigurator.cli import cli_generate
        r     = cli_generate(model_path=req.model_path, total_gpus=req.total_gpus,
                             system=req.system, backend=req.backend)
        par   = r.get("parallelism", {})
        agg_p = r.get("generator_params", {}).get("params", {}).get("agg", {})
        return {
            "model_path":      req.model_path,
            "total_gpus":      req.total_gpus,
            "system":          req.system,
            "backend":         req.backend,
            "backend_version": r.get("backend_version"),
            "parallelism": {
                "tp":        par.get("tp"),
                "pp":        par.get("pp"),
                "replicas":  par.get("replicas"),
                "gpus_used": par.get("gpus_used"),
            },
            "serving": {
                "max_batch_size":  agg_p.get("max_batch_size"),
                "max_num_tokens":  agg_p.get("max_num_tokens"),
                "gpus_per_worker": agg_p.get("gpus_per_worker"),
            },
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query")
def query(req: QueryRequest, _: str = Depends(verify_token)):
    """
    Quick agg vs disagg sweep (cli_default).
    Best for: first-pass sizing — model + GPU count + SLA targets.
    """
    try:
        from aiconfigurator.cli import cli_default
        kwargs = dict(
            model_path=req.model_path, total_gpus=req.total_gpus,
            system=req.system, backend=req.backend,
            isl=req.isl, osl=req.osl, prefix=req.prefix,
            database_mode=req.database_mode,
        )
        if req.ttft is not None:            kwargs["ttft"]            = req.ttft
        if req.tpot is not None:            kwargs["tpot"]            = req.tpot
        if req.request_latency is not None: kwargs["request_latency"] = req.request_latency

        result, log = capture_stdout(cli_default, **kwargs)
        out = serialize_cli_result(result, req.top_n)
        out["debug_log"] = log
        out["request"]   = dict(
            model_path=req.model_path, total_gpus=req.total_gpus,
            system=req.system, backend=req.backend,
            isl=req.isl, osl=req.osl,
            ttft_target=req.ttft, tpot_target=req.tpot,
            database_mode=req.database_mode,
        )
        return out
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query/agg")
def query_agg(req: AggQueryRequest, _: str = Depends(verify_token)):
    """
    Full aggregated (IFB) Pareto estimation (cli_exp).
    Supports quant modes, backend version, parallelism search space.
    """
    try:
        from aiconfigurator.cli import cli_exp

        exp_cfg = {
            "mode":          "patch",
            "serving_mode":  "agg",
            "model_path":    req.model_path,
            "total_gpus":    req.total_gpus,
            "system_name":   req.system,
            "backend_name":  req.backend,
            "isl":           req.isl,
            "osl":           req.osl,
            "prefix":        req.prefix,
            "enable_wideep": req.enable_wideep,
        }
        if req.backend_version:   exp_cfg["backend_version"] = req.backend_version
        if req.database_mode:     exp_cfg["database_mode"]   = req.database_mode
        if req.ttft is not None:  exp_cfg["ttft"]            = req.ttft
        if req.tpot is not None:  exp_cfg["tpot"]            = req.tpot
        if req.request_latency:   exp_cfg["request_latency"] = req.request_latency
        if req.nextn:             exp_cfg["nextn"]            = req.nextn

        config_patch = {}

        # Quantization
        quant = {}
        if req.gemm_quant_mode:    quant["gemm_quant_mode"]    = req.gemm_quant_mode
        if req.kvcache_quant_mode: quant["kvcache_quant_mode"] = req.kvcache_quant_mode
        if req.fmha_quant_mode:    quant["fmha_quant_mode"]    = req.fmha_quant_mode
        if req.moe_quant_mode:     quant["moe_quant_mode"]     = req.moe_quant_mode
        if quant:
            config_patch["agg_worker_config"] = quant

        # Parallelism search space
        par = {}
        if req.tp_list: par["tp_list"] = [int(x) for x in req.tp_list.split(",")]
        if req.pp_list: par["pp_list"] = [int(x) for x in req.pp_list.split(",")]
        if req.dp_list: par["dp_list"] = [int(x) for x in req.dp_list.split(",")]
        if par:
            config_patch.setdefault("agg_worker_config", {}).update(par)

        if config_patch:
            exp_cfg["config"] = config_patch

        result, log = capture_stdout(cli_exp, config={"exp_agg": exp_cfg})
        out = serialize_cli_result(result, req.top_n)
        out["debug_log"] = log
        out["request"]   = dict(
            model_path=req.model_path, total_gpus=req.total_gpus,
            system=req.system, backend=req.backend,
            isl=req.isl, osl=req.osl,
        )
        return out
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query/disagg")
def query_disagg(req: DisaggQueryRequest, _: str = Depends(verify_token)):
    """
    Full disaggregated Pareto estimation (cli_exp).
    Supports separate prefill/decode systems (heterogeneous),
    per-worker quant, and advanced search space constraints.
    """
    try:
        from aiconfigurator.cli import cli_exp

        decode_system  = req.decode_system        or req.prefill_system
        decode_backend = req.decode_backend        or req.prefill_backend
        decode_dbmode  = req.decode_database_mode  or req.prefill_database_mode

        exp_cfg = {
            "mode":               "patch",
            "serving_mode":       "disagg",
            "model_path":         req.model_path,
            "total_gpus":         req.total_gpus,
            "system_name":        req.prefill_system,
            "decode_system_name": decode_system,
            "backend_name":       req.prefill_backend,
            "isl":                req.isl,
            "osl":                req.osl,
            "prefix":             req.prefix,
            "enable_wideep":      req.enable_wideep,
        }
        if req.prefill_backend_version: exp_cfg["backend_version"] = req.prefill_backend_version
        if req.prefill_database_mode:   exp_cfg["database_mode"]   = req.prefill_database_mode
        if req.ttft is not None:        exp_cfg["ttft"]            = req.ttft
        if req.tpot is not None:        exp_cfg["tpot"]            = req.tpot
        if req.request_latency:         exp_cfg["request_latency"] = req.request_latency
        if req.nextn:                   exp_cfg["nextn"]            = req.nextn

        config_patch = {}

        # Prefill quant
        p_quant = {}
        if req.prefill_gemm_quant:    p_quant["gemm_quant_mode"]    = req.prefill_gemm_quant
        if req.prefill_kvcache_quant: p_quant["kvcache_quant_mode"] = req.prefill_kvcache_quant
        if req.prefill_fmha_quant:    p_quant["fmha_quant_mode"]    = req.prefill_fmha_quant
        if req.prefill_moe_quant:     p_quant["moe_quant_mode"]     = req.prefill_moe_quant
        if p_quant:
            config_patch["prefill_worker_config"] = p_quant

        # Decode quant
        d_quant = {}
        if req.decode_gemm_quant:    d_quant["gemm_quant_mode"]    = req.decode_gemm_quant
        if req.decode_kvcache_quant: d_quant["kvcache_quant_mode"] = req.decode_kvcache_quant
        if req.decode_fmha_quant:    d_quant["fmha_quant_mode"]    = req.decode_fmha_quant
        if req.decode_moe_quant:     d_quant["moe_quant_mode"]     = req.decode_moe_quant
        if d_quant:
            config_patch["decode_worker_config"] = d_quant

        # Replica / search space
        replica_cfg = {}
        if req.num_gpu_list:
            replica_cfg["num_gpu_per_replica"] = [int(x) for x in req.num_gpu_list.split(",")]
        if req.max_num_gpu:
            replica_cfg["max_gpu_per_replica"] = req.max_num_gpu
        if req.prefill_max_num_worker != 32:
            replica_cfg["max_prefill_worker"]  = req.prefill_max_num_worker
        if req.decode_max_num_worker != 32:
            replica_cfg["max_decode_worker"]   = req.decode_max_num_worker
        if replica_cfg:
            config_patch["replica_config"] = replica_cfg

        # Batch size constraints
        adv = {}
        if req.prefill_max_batch_size != 1:
            adv["prefill_max_batch_size"] = req.prefill_max_batch_size
        if req.decode_max_batch_size != 512:
            adv["decode_max_batch_size"]  = req.decode_max_batch_size
        if adv:
            config_patch["advanced_tuning_config"] = adv

        if config_patch:
            exp_cfg["config"] = config_patch

        result, log = capture_stdout(cli_exp, config={"exp_disagg": exp_cfg})
        out = serialize_cli_result(result, req.top_n)
        out["debug_log"] = log
        out["request"]   = dict(
            model_path=req.model_path, total_gpus=req.total_gpus,
            prefill_system=req.prefill_system, decode_system=decode_system,
            prefill_backend=req.prefill_backend, decode_backend=decode_backend,
            isl=req.isl, osl=req.osl,
        )
        return out
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/estimate")
def estimate(req: EstimateRequest, _: str = Depends(verify_token)):
    """
    Static single-config inference estimate (cli_estimate).
    Returns per-op latency breakdown + memory + throughput.
    Key use case: 'how many tokens/sec does THIS exact config give me?'
    Also answers: 'how many H100s do I need for 100M tokens/day?'
    """
    try:
        from aiconfigurator.cli.api import cli_estimate

        kwargs = dict(
            model_path=req.model_path,
            system_name=req.system,
            mode=req.mode,
            backend_name=req.backend,
            database_mode=req.database_mode,
            isl=req.isl,
            osl=req.osl,
            batch_size=req.batch_size,
            tp_size=req.tp_size,
            pp_size=req.pp_size,
            attention_dp_size=req.dp_size,
        )
        optional = {
            "backend_version":           req.backend_version,
            "moe_tp_size":               req.moe_tp_size,
            "moe_ep_size":               req.moe_ep_size,
            "gemm_quant_mode":           req.gemm_quant_mode,
            "kvcache_quant_mode":        req.kvcache_quant_mode,
            "fmha_quant_mode":           req.fmha_quant_mode,
            "moe_quant_mode":            req.moe_quant_mode,
            "comm_quant_mode":           req.comm_quant_mode,
            "decode_system_name":        req.decode_system,
            "prefill_tp_size":           req.prefill_tp_size,
            "prefill_pp_size":           req.prefill_pp_size,
            "prefill_attention_dp_size": req.prefill_dp_size,
            "prefill_moe_tp_size":       req.prefill_moe_tp_size,
            "prefill_moe_ep_size":       req.prefill_moe_ep_size,
            "prefill_batch_size":        req.prefill_batch_size,
            "prefill_num_workers":       req.prefill_num_workers,
            "decode_tp_size":            req.decode_tp_size,
            "decode_pp_size":            req.decode_pp_size,
            "decode_attention_dp_size":  req.decode_dp_size,
            "decode_moe_tp_size":        req.decode_moe_tp_size,
            "decode_moe_ep_size":        req.decode_moe_ep_size,
            "decode_batch_size":         req.decode_batch_size,
            "decode_num_workers":        req.decode_num_workers,
            "free_gpu_memory_fraction":  req.free_gpu_memory_fraction,
            "max_seq_len":               req.max_seq_len,
        }
        for k, v in optional.items():
            if v is not None:
                kwargs[k] = v

        r   = cli_estimate(**kwargs)
        raw = r.raw or {}

        per_ops = r.per_ops_data or {}
        mix     = per_ops.get("mix_step", {})
        genonly = per_ops.get("genonly_step", {})
        sched   = per_ops.get("scheduling", {})

        # Derived: tokens/day capacity of this config
        tokens_per_s_gpu = clean(raw.get("tokens/s/gpu"))
        num_gpus         = clean(raw.get("num_total_gpus"))
        tokens_per_day   = None
        if tokens_per_s_gpu and num_gpus:
            tokens_per_day = round(float(tokens_per_s_gpu) * float(num_gpus) * 86400)

        return {
            "performance": {
                "ttft_ms":            clean(r.ttft),
                "tpot_ms":            clean(r.tpot),
                "tokens_per_s":       clean(raw.get("tokens/s")),
                "tokens_per_s_gpu":   tokens_per_s_gpu,
                "tokens_per_s_user":  clean(raw.get("tokens/s/user")),
                "seq_per_s":          clean(raw.get("seq/s")),
                "request_latency_ms": clean(raw.get("request_latency")),
                "tokens_per_day":     tokens_per_day,   # ← key for gpu.calc "100M tokens/day" question
            },
            "memory_gib": {
                "total":       clean(raw.get("memory")),
                "weights":     clean(raw.get("weights_memory_gib")),
                "kvcache":     clean(raw.get("kvcache_memory_gib")),
                "activations": clean(raw.get("activations_memory_gib")),
            },
            "config": {
                "model_path":      r.model_path,
                "system":          r.system_name,
                "backend":         r.backend_name,
                "backend_version": r.backend_version,
                "mode":            r.mode,
                "isl":             r.isl,
                "osl":             r.osl,
                "batch_size":      r.batch_size,
                "tp_size":         r.tp_size,
                "pp_size":         r.pp_size,
                "num_total_gpus":  clean(raw.get("num_total_gpus")),
                "parallel":        raw.get("parallel"),
                "gemm_quant":      raw.get("gemm"),
                "kvcache_quant":   raw.get("kvcache"),
                "fmha_quant":      raw.get("fmha"),
                "moe_quant":       raw.get("moe"),
            },
            "per_op_latency_ms": {
                "context":    {k: clean(v) for k, v in mix.items()},
                "generation": {k: clean(v) for k, v in genonly.items()},
            },
            "scheduling": {
                "num_mix_steps":           clean(sched.get("num_mix_steps")),
                "num_genonly_steps":        clean(sched.get("num_genonly_steps")),
                "mix_step_latency_ms":      clean(sched.get("mix_step_latency_ms")),
                "genonly_step_latency_ms":  clean(sched.get("genonly_step_latency_ms")),
            },
            "kv_cache_warning": r.kv_cache_warning,
            "raw": clean_dict(raw),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
