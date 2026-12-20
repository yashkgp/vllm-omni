"""Time native two-stage Audio8 in a fresh Omni process per checkout."""
import copy
import hashlib
import json
import sys
import time
from pathlib import Path

texts = ["Hello, world.", "The quick brown fox jumps over the lazy dog.",
         "Today is a beautiful day.", "Please open the window."]

def run():
    import torch
    from transformers import AutoTokenizer
    from vllm_omni import Omni
    from vllm_omni.model_executor.models.audio8_tts.prompt_utils import build_text_only_prompt_ids
    from vllm_omni.model_executor.models.audio8_tts import audio8_tts_slow_ar
    variant = sys.argv[1]
    root = Path.cwd()
    assert Path(audio8_tts_slow_ar.__file__).is_relative_to(root / variant)
    model = str(root / "model")
    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=False)
    omni = Omni(model=model,
                deploy_config=str(root / variant / "vllm_omni/deploy/audio8_tts.yaml"),
                trust_remote_code=False, stage_init_timeout=450)
    def request(indices, kind, trial, params=None):
        start = time.perf_counter()
        inputs = []
        for i in indices:
            ids, normalized = build_text_only_prompt_ids(tokenizer, texts[i])
            inputs.append({"prompt_token_ids":ids,"additional_information":{"text":[normalized]}})
        responses = list(omni.generate(inputs, sampling_params_list=params, use_tqdm=False))
        items = [out.outputs[0].multimodal_output for out in responses if out is not None and out.outputs]
        assert len(items) == len(indices), len(items)
        hashes = []
        for j,mm in enumerate(items):
            audio = mm.get("model_outputs", mm.get("audio"))
            if isinstance(audio,list):
                audio = torch.cat([torch.as_tensor(chunk).reshape(-1) for chunk in audio])
            pcm = torch.as_tensor(audio).float().reshape(-1).cpu()
            elapsed = time.perf_counter()-start
            sr = int(mm["sr"][-1] if isinstance(mm["sr"],list) else mm["sr"])
            assert sr==44100 and torch.isfinite(pcm).all() and pcm.abs().max()>1e-3 and 0.3<pcm.numel()/sr<10
            data = pcm.numpy().tobytes()
            hashes.append(hashlib.sha256(data).hexdigest())
            row = dict(variant=variant,kind=kind,trial=trial,text=texts[indices[j]],seconds=elapsed,
                       audio_s=pcm.numel()/sr,rtf=elapsed*sr/pcm.numel(),sha256=hashes[-1])
            print("RESULT",json.dumps(row),flush=True)
            with open(f"{variant}.jsonl","a") as f:
                print(json.dumps(row),file=f)
        assert len(set(hashes))==len(hashes)
        return hashes
    try:
        for trial in range(-2,10):
            for i in range(2):
                request([i],"single",trial)
        for batch in [2,3,4,1]:
            request(list(range(batch)),"batch",batch)
        for trial in range(2):
            params=copy.deepcopy(omni.default_sampling_params_list)
            params[0].extra_args={**(params[0].extra_args or {}),"tts_local_seed":17}
            request([0],"local_seed",trial,params)
    finally:
        omni.close()
if __name__ == "__main__":
    run()
