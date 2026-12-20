"""Run inside the checkpoint directory with ../src at baseline and ../proj on PYTHONPATH."""

import importlib.util
import json
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoTokenizer, Qwen2Config
from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
from vllm.distributed.parallel_state import (
    cleanup_dist_env_and_memory,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm_omni.model_executor.models.audio8_tts import audio8_tts_slow_ar as optimized

spec = importlib.util.spec_from_file_location(
    optimized.__package__ + ".original",
    "../src/vllm_omni/model_executor/models/audio8_tts/audio8_tts_slow_ar.py",
)
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)
torch.set_num_threads(4)
tokenizer = AutoTokenizer.from_pretrained(".", trust_remote_code=False)
assert tokenizer.convert_tokens_to_ids("<|im_end|>") == 151645


def config_for_gpu():
    hf = optimized.Audio8TTSConfig(**json.loads(Path("config.json").read_text()))
    Qwen2Config(
        **{
            k: v
            for k, v in hf.text_config.to_dict().items()
            if k not in ["model_type", "architectures"]
        },
        architectures=["Qwen2ForCausalLM"],
    ).save_pretrained("bootstrap_config")
    cfg = VllmConfig(
        model_config=ModelConfig(
            model=str(Path("bootstrap_config").resolve()),
            skip_tokenizer_init=True,
            dtype=torch.bfloat16,
            enforce_eager=True,
        )
    )
    cfg.model_config.hf_config = hf
    cfg.model_config.model = str(Path.cwd())
    return cfg


def load(module, cfg):
    with set_current_vllm_config(cfg):
        torch.set_default_dtype(torch.bfloat16)
        with torch.device("cuda:0"):
            model = module.Audio8TTSSlowARForConditionalGeneration(vllm_config=cfg)
        torch.set_default_dtype(torch.float32)
        with safe_open("model.safetensors", framework="pt") as f:
            loaded = model.load_weights((k, f.get_tensor(k)) for k in f.keys())
        assert not set(dict(model.named_parameters())) - loaded
        from vllm.model_executor.model_loader.utils import process_weights_after_loading

        process_weights_after_loading(model, cfg.model_config, torch.device("cuda:0"))
        print(module.__name__, len(loaded), model.lm_head.weight.shape)
        return model.eval()


@torch.inference_mode()
def probe(model):
    torch.manual_seed(42)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        ptr = None
        for batch in [1, 2, 4, 1]:
            ids = torch.arange(batch, device="cuda") + model._semantic_begin_id
            emb = torch.randn((batch, 896), device="cuda", dtype=torch.bfloat16)
            hidden = torch.randn_like(emb)

            def frame():
                return model.mtp(
                    ids, emb, hidden, emb, temperature=0.7, top_p=0.9, top_k=50
                )

            for _ in range(3):
                frame()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                out = frame()
            stream.synchronize()
            buffers = (
                model.fast_ar._k_cache,
                model.fast_ar._v_cache,
                model.fast_ar._pos_ids,
            )
            addresses = [b.data_ptr() for b in buffers]
            if ptr is None:
                ptr = addresses
            assert addresses == ptr
            codes = []
            for trial in range(10):
                hidden.normal_()
                ids.add_(1)
                seed = 100 + trial
                torch.cuda.manual_seed(seed)
                ref = frame()
                torch.cuda.manual_seed(seed)
                graph.replay()
                stream.synchronize()
                for a, b in zip(ref, out):
                    torch.testing.assert_close(a, b, atol=0, rtol=0)
                codes.append(out[1].tolist())
            print(
                "GRAPH_EQUIVALENCE",
                batch,
                len(codes),
                "all codes and embeddings exact, stable scratch",
                flush=True,
            )
    torch.cuda.current_stream().wait_stream(stream)


torch.cuda.set_device(0)
cfg = config_for_gpu()
cfg.scheduler_config.max_num_seqs = 4
with set_current_vllm_config(cfg):
    init_distributed_environment(
        world_size=1,
        rank=0,
        local_rank=0,
        backend="nccl",
        distributed_init_method=Path("pg-probe").resolve().as_uri(),
    )
    initialize_model_parallel(backend="nccl")
    try:
        probe(load(optimized, cfg))
    finally:
        cleanup_dist_env_and_memory()
