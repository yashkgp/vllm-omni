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


def head_test(models):
    timings = []
    for batch in [1, 4, 8]:
        torch.manual_seed(42)
        x = torch.randn(batch, 896, device="cuda", dtype=torch.bfloat16)
        a, b = [m.compute_logits(x) for m in models.values()]
        finite = torch.isfinite(a)
        assert torch.equal(finite, torch.isfinite(b))
        print(
            "logits",
            batch,
            torch.equal(a, b),
            (a[finite] - b[finite]).abs().max().item(),
        )
        torch.testing.assert_close(a, b)
        for j in range(22):
            for name in list(models)[:: (-1 if j % 2 else 1)]:
                m = models[name]
                start, end = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                start.record()
                for _ in range(100):
                    m.compute_logits(x)
                end.record()
                end.synchronize()
                if j >= 2:
                    timings.append(
                        dict(
                            batch=batch,
                            model=name,
                            trial=j - 1,
                            ms=start.elapsed_time(end) / 100,
                        )
                    )
    Path("head.json").write_text(json.dumps(timings, indent=2))


torch.cuda.set_device(0)
print(torch.cuda.get_device_name(), torch.__version__, torch.version.cuda)
cfg = config_for_gpu()
with set_current_vllm_config(cfg):
    init_distributed_environment(
        world_size=1,
        rank=0,
        local_rank=0,
        backend="nccl",
        distributed_init_method=Path("pg-init").resolve().as_uri(),
    )
    initialize_model_parallel(backend="nccl")
    try:
        models = {
            "original": load(original, cfg),
            "optimized": load(optimized, config_for_gpu()),
        }
        head_test(models)
    finally:
        cleanup_dist_env_and_memory()
