# Audio8 generated speech and benchmark records

All outputs here are model-generated. The [Audio8-TTS-Preview-0.6b checkpoint](https://huggingface.co/Audio8/Audio8-TTS-Preview-0.6b/tree/20e519d6e2c485ea1544f95f1fcaa6de6712bfc2) ran on a single NVIDIA A10G (23,028 MiB, driver 620.70.10) using Python 3.12, torch 2.14.0+cu130, vLLM 0.35.0 and Transformers 5.22.0. OpenAI Codex helped implement, benchmark and document these changes.

| Variant | vLLM-Omni revision | Time for 20 requests | RTF | Highest device memory sample |
| --- | --- | ---: | ---: | ---: |
| [src](src.jsonl) | 99462688089bd489a7016c823a3f564690062f93 | 60.146 s | 1.330 | 5,440 MiB |
| [fast](fast.jsonl) | c4397ff23cc6a88af7eb1aee8a78d5c150d77be3 | 21.189 s | 0.468 | 5,462 MiB |
| [proj](proj.jsonl) | feb2d66f33c44869b7e0b6bf73a42e58c03350de | 60.400 s | 1.335 | 5,748 MiB |

The table pins the exact GPU benchmark revisions. The Fast AR submission 8b11969ab6fc82e658e9ffa4a3aa18aa12544622 only removes two comments after the run. The projection submission 2b3e330f5dd971c009f76f9f2dfaeaf08a89e94c restores a parameter check for packed heads and adds a CPU test. GPU testing covered the dense head before this guard change.

Each candidate was compared independently to src. Run order was src, fast, proj. Each process used the stock two-stage offline configuration, temperature 0.7, top-k 50, top-p 0.9, seed 42 and no request-local seed for timing. Only single requests with trial ≥ 0 count toward latency. The two negative trials per text warm up each engine. RTF is elapsed wall time divided by generated duration. Each .mem file records device-wide memory in MiB sampled at 500 ms, including startup and the separate functional checks.

## Paired generated audio

The base, Fast AR and projection outputs for trial 0 share the same float32 PCM bytes for each prompt. The links below give one lossless copy per unique waveform. The audio was retained from an earlier native baseline and projection run at base 1f40690aa411ebf8aa9a84cbadc04b87c9c7676f. The current run recorded PCM hashes. The earlier files were matched by content to each new trial 0 record and wrapped as mono float32 WAV. To verify, hash the decoded little-endian float32 samples, excluding the WAV header.

| Text | Sample rate | Samples | PCM SHA-256 |
| --- | ---: | ---: | --- |
| [Hello, world.](generated-0.wav) | 44100 Hz | 51200 | 14c1de6c91fbe2a646b326384395a6b2ff6b4d220d57d402a824df5f1ae580d8 |
| [The quick brown fox jumps over the lazy dog.](generated-1.wav) | 44100 Hz | 163840 | 9a452537e7de8f5c8dd28892351b855308f6429d8e145bc7fbbd1ff808896f8f |

All 20 corresponding timed hashes and the two extra local-seed checks match on each branch. The extra batch sequence uses the shared RNG and is a smoke test only. Zero of ten batch hashes matched for fast and three of ten for proj. Scheduling was uncontrolled. Only the final offline waveforms were measured. No first-packet, listening quality or throughput claim.

## Reproduction

Place the three source checkouts in src, fast and proj, and the checkpoint in model alongside the scripts. Run in a fresh directory without the existing JSONL results. Use the PyTorch environment's CUDA libraries. Run each command from the parent directory.

```bash
export VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
for variant in src fast proj; do
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > "$variant.mem" &
    monitor=$!
    PYTHONPATH="$PWD/$variant" python -u native.py "$variant"
    kill "$monitor"
done
python analyze.py
(cd model && PYTHONPATH="$PWD/../proj" python -u ../head.py)
(cd model && PYTHONPATH="$PWD/../fast" python -u ../probe.py)
```

[head.json](head.json) records the isolated projection measurements in milliseconds per call. Each CUDA-event interval contains 100 calls. Both variants ran two warm-ups and 20 timed rounds in alternating order. The fixed-input graph probe compares ten eager and replay pairs at each batch size 1, 2, 4 and 1 in sequence, using equal CUDA seeds and checking buffer addresses, predicted codebooks and embeddings.
