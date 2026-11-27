#!/usr/bin/env python3
"""Stage A module 3 — THE TOY PROOF (notes/brief-A3.md §5).

Trains an attention source LM, converts it zero-shot to a LightMixer model,
briefly finetunes (recovers) the conversion, and trains a native LightMixer
from scratch at the same budget — then writes results/toy/proof_report.md
and results/toy/proof_results.json with the real numbers.

Run (CPU only, PYTHONPATH cleared — see Project_state.md):
    cd /home/walker/projects/lightmix && \
        PYTHONPATH= /usr/bin/python3.10 scripts/toy_proof.py
Plumbing validation first:
    ... scripts/toy_proof.py --smoke

Config note (documented deviation, measured on this box): the brief's
B32/T256/d128 config OOM-kills on the 8 GB Jetson (≈1.6 GB of mixer
activations per layer saved for backward) and would run hours; the shrunk
bounded config below peaks at ~1.3 GB and lands ≈17 min total.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from lightmix.baseline import TinyAttentionLM, to_source_tensors  # noqa: E402
from lightmix.blocks import LightMixerDecoderModel  # noqa: E402
from lightmix.convert import ModelSpec, load_converted  # noqa: E402
from lightmix.data import TinyCharCorpus  # noqa: E402
from lightmix.generate import generate, generate_streaming, set_backend  # noqa: E402
from lightmix.train import evaluate, resolve_device, train  # noqa: E402

RESULTS = ROOT / "results" / "toy"


# --------------------------------------------------------------------------- #
# bounded config (see module docstring for the shrink rationale)
# --------------------------------------------------------------------------- #
CONFIG = {
    "n_layers": 4,
    "d_model": 64,
    "d_ff": 256,
    "seq_len": 128,
    "batch": 8,
    "window": 64,
    "modes": 32,
    "n_heads": 4,
    "ffn_act": "swiglu",
    "tie_embeddings": True,
    "source_steps": 600,
    "recovery_steps": 250,
    "lr": 1e-3,
    "recovery_lr": 1e-3,
    "warmup": 60,
    "recovery_warmup": 25,
    "corpus_bytes": 600_000,
    "val_fraction": 0.1,
    "seed": 2026,
}
SMOKE_OVERRIDES = {
    "source_steps": 24,
    "recovery_steps": 12,
    "corpus_bytes": 60_000,
}

_T0 = time.perf_counter()


def log(msg: str) -> None:
    print(f"[toy_proof {time.perf_counter() - _T0:7.1f}s] {msg}", flush=True)


def phase(title: str) -> None:
    log(f"--- {title} " + "-" * max(0, 60 - len(title)))


def ppl(loss: float) -> float:
    return math.exp(loss)


def full_val(model, corpus, cfg) -> float:
    return float(evaluate(
        model, corpus, seq_len=cfg["seq_len"], batch_size=32, split="val"
    ))


def curve_table(curve) -> str:
    """Compact (step, train, val) table from a train() curve dict."""
    rows = ["| step | train | val |", "|---:|---:|---:|"]
    val = dict(zip(curve["val_step"], curve["val_loss"]))
    logs = dict(zip(curve["log_step"], curve["train_loss"]))
    for step in sorted(set(logs) | set(val)):
        t = f"{logs[step]:.4f}" if step in logs else "—"
        v = f"{val[step]:.4f}" if step in val else "—"
        rows.append(f"| {step} | {t} | {v} |")
    return "\n".join(rows)


def mixer_dynamics(model) -> dict:
    """Per-layer mixer parameter snapshot (informs module 4's noise model)."""
    layers = {}
    for i, block in enumerate(model.layers):
        m = block.mixer
        w = m.weight.detach()
        layers[f"layer_{i}"] = {
            "weight_abs_mean": float(w.abs().mean()),
            "weight_real_abs_mean": float(w.real.abs().mean()),
            "weight_imag_abs_mean": float(w.imag.abs().mean()),
            "threshold_mean": float(m.threshold.detach().mean()),
            "threshold_max": float(m.threshold.detach().max()),
            "modrelu_bias": float(m.modrelu_bias.detach()),
        }
    return layers


def noise_stage_probe(model, corpus, cfg, std=0.01, max_windows=128) -> dict:
    """Which photonic boundary hurts most at small additive noise (module-4
    parameterisation evidence).  monkeypatches photonic_noise_hook per stage,
    measures the val-loss delta on a fixed window subset.
    """
    import types

    out = {"noise_std": std, "max_windows": max_windows}
    base = float(evaluate(model, corpus, seq_len=cfg["seq_len"], batch_size=32,
                          max_windows=max_windows))
    out["clean"] = base
    mixers = [b.mixer for b in model.layers]

    def hook_for(stage):
        def hook(self, signal, s):
            if s == stage:
                return signal + torch.randn_like(signal) * std
            return signal
        return hook

    saved = [type(m).photonic_noise_hook for m in mixers]
    try:
        for stage in ("window_in", "spectrum", "mixed_window"):
            for m, orig in zip(mixers, saved):
                m.photonic_noise_hook = types.MethodType(hook_for(stage), m)
            out[stage] = float(evaluate(
                model, corpus, seq_len=cfg["seq_len"], batch_size=32,
                max_windows=max_windows,
            ))
            for m, orig in zip(mixers, saved):
                del m.photonic_noise_hook  # un-shadow: class method returns
        # sanity: hooks removed -> back to clean
        assert abs(float(evaluate(model, corpus, seq_len=cfg["seq_len"],
                                  batch_size=32, max_windows=max_windows)) - base) < 1e-9
    finally:
        for m in mixers:
            if "photonic_noise_hook" in m.__dict__:
                del m.__dict__["photonic_noise_hook"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true",
                    help="tiny steps — validate the plumbing only")
    args = ap.parse_args()

    cfg = dict(CONFIG)
    if args.smoke:
        cfg.update(SMOKE_OVERRIDES)
        cfg["recovery_lr"] = 1e-3
    RESULTS.mkdir(parents=True, exist_ok=True)
    device = resolve_device(None)
    torch.manual_seed(cfg["seed"])
    log(f"device: {device}  smoke={args.smoke}  config={cfg}")

    # ===================================================================== #
    phase("0. corpus")
    corpus = TinyCharCorpus(
        target_bytes=cfg["corpus_bytes"], seed=cfg["seed"],
        val_fraction=cfg["val_fraction"],
    )
    log(f"corpus: {len(corpus.text)} chars | vocab {corpus.vocab_size} | "
        f"train {len(corpus.train_ids)} / val {len(corpus.val_ids)} ids | "
        f"modules {corpus.modules_used[:3]}… ({len(corpus.modules_used)} files)")

    spec = ModelSpec(
        n_layers=cfg["n_layers"], d_model=cfg["d_model"], d_ff=cfg["d_ff"],
        vocab=corpus.vocab_size, ffn_act=cfg["ffn_act"],
        tie_embeddings=cfg["tie_embeddings"],
    )

    # ---- init-scale ladder anchors (cheap forwards) ---------------------- #
    fresh_src = TinyAttentionLM(spec, n_heads=cfg["n_heads"])
    fresh_nat = LightMixerDecoderModel(spec, window=cfg["window"], modes=cfg["modes"])
    ladder = {
        "uniform_ln_vocab": math.log(corpus.vocab_size),
        "fresh_attention_init": float(evaluate(
            fresh_src, corpus, seq_len=cfg["seq_len"], batch_size=32, max_windows=8)),
        "fresh_native_mixer_init": float(evaluate(
            fresh_nat, corpus, seq_len=cfg["seq_len"], batch_size=32, max_windows=8)),
    }
    del fresh_src, fresh_nat
    log(f"init ladder: {ladder}")

    # ===================================================================== #
    phase("1. source: train TinyAttentionLM")
    source = TinyAttentionLM(spec, n_heads=cfg["n_heads"])
    src_curve = train(
        source, corpus, cfg["source_steps"], lr=cfg["lr"],
        batch_size=cfg["batch"], seq_len=cfg["seq_len"],
        warmup_steps=cfg["warmup"], eval_every=max(1, cfg["source_steps"] // 6),
        eval_windows=16, log_every=max(1, cfg["source_steps"] // 6),
        checkpoint_path=str(RESULTS / "source.pt"), print_fn=log,
    )
    src_val = full_val(source, corpus, cfg)
    log(f"SOURCE: params {source.num_parameters():,} final_train "
        f"{src_curve['final_train']:.4f} final_val {src_val:.4f} "
        f"ppl {ppl(src_val):.2f}")

    # ===================================================================== #
    phase("2. converted zero-shot (identity mixer) — THE HEADLINE")
    converted = load_converted(
        spec, to_source_tensors(source), window=cfg["window"],
        modes=cfg["modes"], source_format="hf", backend="fft",
    )
    torch.save({
        "state_dict": converted.state_dict(),
        "note": "zero-shot conversion of the trained source (identity mixer)",
    }, RESULTS / "converted_zero_shot.pt")
    zs_val = full_val(converted, corpus, cfg)
    zs_gap = zs_val - src_val
    log(f"ZERO-SHOT: val {zs_val:.4f} ppl {ppl(zs_val):.2f} "
        f"GAP vs source: +{zs_gap:.4f} nats")

    # Controlled variant (attention-ablated, zero-init mixer) — isolates the
    # identity-init residual-scale damage from the attention-information loss.
    abl = load_converted(
        spec, to_source_tensors(source), window=cfg["window"],
        modes=cfg["modes"], source_format="hf", backend="fft",
    )
    abl_sd = dict(abl.state_dict())
    for k in list(abl_sd):
        if k.endswith("mixer.weight") or k.endswith("mixer.threshold"):
            abl_sd[k] = torch.zeros_like(abl_sd[k])
    abl.load_state_dict(abl_sd)
    abl_val = full_val(abl, corpus, cfg)
    log(f"ABLATION CONTROL (zero-init mixer = attention removed, weights "
        f"otherwise transplanted): val {abl_val:.4f}")
    del abl, abl_sd

    # ===================================================================== #
    phase("3. recovered: brief finetune of the converted model")
    rec_curve = train(
        converted, corpus, cfg["recovery_steps"], lr=cfg["recovery_lr"],
        batch_size=cfg["batch"], seq_len=cfg["seq_len"],
        warmup_steps=cfg["recovery_warmup"],
        eval_every=max(1, cfg["recovery_steps"] // 5),
        eval_windows=16, log_every=max(1, cfg["recovery_steps"] // 5),
        checkpoint_path=str(RESULTS / "recovered.pt"), print_fn=log,
    )
    rec_val = full_val(converted, corpus, cfg)
    log(f"RECOVERED: val {rec_val:.4f} ppl {ppl(rec_val):.2f} "
        f"(zero-shot was {zs_val:.4f}; slope "
        f"{(zs_val - rec_val) / max(1, cfg['recovery_steps']) * 100:.2f} "
        f"nats/100 steps)")

    # ===================================================================== #
    phase("4. native: train LightMixerDecoderModel from scratch, same budget")
    native = LightMixerDecoderModel(
        spec, window=cfg["window"], modes=cfg["modes"], backend="fft",
    )
    nat_curve = train(
        native, corpus, cfg["source_steps"], lr=cfg["lr"],
        batch_size=cfg["batch"], seq_len=cfg["seq_len"],
        warmup_steps=cfg["warmup"], eval_every=max(1, cfg["source_steps"] // 6),
        eval_windows=16, log_every=max(1, cfg["source_steps"] // 6),
        checkpoint_path=str(RESULTS / "native.pt"), print_fn=log,
    )
    nat_val = full_val(native, corpus, cfg)
    log(f"NATIVE: params {native.num_parameters():,} final_train "
        f"{nat_curve['final_train']:.4f} final_val {nat_val:.4f} "
        f"ppl {ppl(nat_val):.2f}")

    # ===================================================================== #
    phase("5. generation samples + parity checks")
    n_new = 120 if not args.smoke else 24
    prompts = {"def ": corpus.encode("def "), "class ": corpus.encode("class ")}

    def sample(model, key, temperature, n, tag):
        g = torch.Generator().manual_seed(cfg["seed"])
        ids = generate(
            model, torch.tensor(prompts[key]).unsqueeze(0), n,
            temperature=temperature, generator=g if temperature > 0 else None,
        )
        text = corpus.decode(ids[0].tolist())
        log(f"[{tag}] t={temperature}: {text[:100]!r}…")
        return text

    samples = {
        "source_greedy": sample(source, "def ", 0.0, n_new, "source"),
        "source_temp0.8": sample(source, "def ", 0.8, n_new, "source"),
        "native_greedy": sample(native, "def ", 0.0, n_new, "native"),
        "native_temp0.8": sample(native, "def ", 0.8, n_new, "native"),
        "source_greedy_class": sample(source, "class ", 0.0, n_new, "source"),
        "native_greedy_class": sample(native, "class ", 0.0, n_new, "native"),
    }

    # backend parity on the trained native model (greedy)
    set_backend(native, "fft")
    g_fft = generate(native, torch.tensor(prompts["class "]).unsqueeze(0),
                     48, temperature=0.0)
    set_backend(native, "mesh")
    g_mesh = generate(native, torch.tensor(prompts["class "]).unsqueeze(0),
                      48, temperature=0.0)
    set_backend(native, "fft")
    parity = {"fft_vs_mesh_greedy": bool(torch.equal(g_fft, g_mesh))}

    # generate vs generate_streaming (greedy) on the trained native model
    p_cls = torch.tensor(prompts["class "]).unsqueeze(0)
    full_g = generate(native, p_cls, 48, temperature=0.0)
    stream_g = generate_streaming(native, p_cls, 48, temperature=0.0)
    parity["generate_vs_streaming_fft"] = bool(torch.equal(full_g, stream_g))
    set_backend(native, "mesh")
    full_m = generate(native, p_cls, 48, temperature=0.0)
    stream_m = generate_streaming(native, p_cls, 48, temperature=0.0)
    set_backend(native, "fft")
    parity["generate_vs_streaming_mesh"] = bool(torch.equal(full_m, stream_m))
    log(f"parity: {parity}")

    # ===================================================================== #
    phase("6. mixer dynamics + noise-stage probe (module-4 evidence)")
    dynamics = {
        "recovered": mixer_dynamics(converted),
        "native": mixer_dynamics(native),
    }
    probe = noise_stage_probe(native, corpus, cfg) if not args.smoke else {}
    log(f"noise-stage probe: {probe}")
    log(f"native mixer dynamics: {dynamics['native']}")

    # ===================================================================== #
    phase("7. write report + json")
    results = {
        "config": cfg,
        "corpus": {
            "chars": len(corpus.text), "vocab": corpus.vocab_size,
            "train_ids": len(corpus.train_ids), "val_ids": len(corpus.val_ids),
            "source": corpus.source,
            "modules_used": corpus.modules_used,
        },
        "device": str(device),
        "wall_seconds": time.perf_counter() - _T0,
        "params": {
            "source_attention": source.num_parameters(),
            "converted_mixer": converted.num_parameters(),
            "native_mixer": native.num_parameters(),
        },
        "init_ladder": ladder,
        "source": {
            "final_train": src_curve["final_train"], "final_val": src_val,
            "val_ppl": ppl(src_val), "best_val": src_curve["best_val"],
            "steps_per_second": src_curve["steps_per_second"],
            "curve": {"log_step": src_curve["log_step"],
                      "train_loss": src_curve["train_loss"],
                      "val_step": src_curve["val_step"],
                      "val_loss": src_curve["val_loss"]},
        },
        "converted_zero_shot": {
            "val": zs_val, "ppl": ppl(zs_val),
            "gap_vs_source_nats": zs_gap,
            "gap_vs_source_ppl_x": ppl(zs_val) / ppl(src_val),
            "ablation_control_zero_init_mixer_val": abl_val,
        },
        "recovered": {
            "steps": cfg["recovery_steps"], "final_train": rec_curve["final_train"],
            "val": rec_val, "ppl": ppl(rec_val),
            "gap_vs_source_nats": rec_val - src_val,
            "nats_recovered_per_100_steps": (zs_val - rec_val)
            / max(1, cfg["recovery_steps"]) * 100,
            "curve": {"log_step": rec_curve["log_step"],
                      "train_loss": rec_curve["train_loss"],
                      "val_step": rec_curve["val_step"],
                      "val_loss": rec_curve["val_loss"]},
        },
        "native": {
            "final_train": nat_curve["final_train"], "final_val": nat_val,
            "val_ppl": ppl(nat_val), "best_val": nat_curve["best_val"],
            "gap_vs_source_nats": nat_val - src_val,
            "steps_per_second": nat_curve["steps_per_second"],
            "curve": {"log_step": nat_curve["log_step"],
                      "train_loss": nat_curve["train_loss"],
                      "val_step": nat_curve["val_step"],
                      "val_loss": nat_curve["val_loss"]},
        },
        "samples": samples,
        "parity": parity,
        "mixer_dynamics": dynamics,
        "noise_stage_probe": probe,
        "deviations": [
            "Brief config B32/T256/d128 OOM-killed on the 8GB Jetson "
            "(≈1.6GB mixer activations per layer saved for backward) and was "
            "projected at hours; shrunk to B8/T128/d64 (measured peak "
            "~1.3GB, ~17min total) — steps 600/250/600 instead of ~3000.",
        ],
    }
    with open(RESULTS / "proof_results.json", "w") as f:
        json.dump(results, f, indent=2)

    md = build_report(results, corpus)
    with open(RESULTS / "proof_report.md", "w") as f:
        f.write(md)
    log(f"written: {RESULTS / 'proof_report.md'}")
    log(f"written: {RESULTS / 'proof_results.json'}")
    log(f"TOTAL WALL: {time.perf_counter() - _T0:.1f}s")


def build_report(r, corpus) -> str:
    """Render proof_report.md from the results dict (verdict appended after
    review by the module-3 owner — see notes/brief-A3.md §5 item 6)."""
    c = r["config"]
    p = r["params"]
    s, z, rec, n = r["source"], r["converted_zero_shot"], r["recovered"], r["native"]
    lad = r["init_ladder"]
    lines = []
    A = lines.append
    A("# Toy proof — attention source vs LightMixer conversion vs native (Stage A, module 3)")
    A("")
    A(f"**Date:** 2026-11-27 · **Box:** Jetson (Linux tegra), CPU only · "
      f"**Wall:** {r['wall_seconds']/60:.1f} min · **Device:** {r['device']}")
    A("")
    A("## Config (bounded; deviation from the brief — see appendix)")
    A("")
    A(f"- Model: `n_layers={c['n_layers']}`, `d_model={c['d_model']}`, "
      f"`d_ff={c['d_ff']}`, `ffn_act={c['ffn_act']}`, tied embeddings, "
      f"vocab {r['corpus']['vocab']}")
    A(f"- Mixer: `window w={c['window']}`, `modes k={c['modes']}` "
      f"(k = w/2 − 1 of {c['window']//2+1} one-sided modes; identity-restricted init)")
    A(f"- Training: seq_len {c['seq_len']}, batch {c['batch']}, AdamW lr "
      f"{c['lr']} (recovery {c['recovery_lr']}), warmup {c['warmup']}/"
      f"{c['recovery_warmup']}, cosine, clip 1.0")
    A(f"- Budgets: source **{c['source_steps']} steps**, recovery "
      f"**{c['recovery_steps']} steps**, native **{c['source_steps']} steps** "
      f"(same budget as source) — "
      f"{c['source_steps']*c['batch']*c['seq_len']:,} tokens each")
    A(f"- Corpus: {r['corpus']['chars']:,} chars of local Python-stdlib source "
      f"(deterministic assembly, {len(r['corpus']['modules_used'])} modules), "
      f"char-level, train {r['corpus']['train_ids']:,} / val "
      f"{r['corpus']['val_ids']:,} (disjoint tail split). "
      f"Every val number below is the full non-overlapping window sweep.")
    A("")
    A("## 1. Source — TinyAttentionLM (real hand-rolled causal attention)")
    A("")
    A(f"- **Params:** {p['source_attention']:,} "
      f"(attention share: {c['n_layers']*4*c['d_model']**2/p['source_attention']*100:.1f}%)")
    A(f"- **Final train loss:** {s['final_train']:.4f} nats")
    A(f"- **Final val loss:** {s['final_val']:.4f} nats → "
      f"**val ppl {s['val_ppl']:.2f}**")
    A(f"- Throughput: {s['steps_per_second']:.2f} steps/s (CPU)")
    A("")
    A(curve_table(s["curve"]))
    A("")
    A("## 2. Converted, zero-shot (THE HEADLINE NUMBER)")
    A("")
    A("`convert()` transplants everything non-attention verbatim, inserts the "
      "identity-init LightMixer, **no training**:")
    A("")
    A(f"- **Val loss:** {z['val']:.4f} nats → **val ppl {z['ppl']:.2e}**")
    A(f"- **Zero-shot gap vs source:** **+{z['gap_vs_source_nats']:.4f} nats** "
      f"({z['gap_vs_source_ppl_x']:.0f}× ppl)")
    A("")
    A("Context ladder (same eval, val head of the sweep):")
    A("")
    A(f"| reference | val loss |")
    A(f"|---|---:|")
    A(f"| uniform (ln vocab) | {lad['uniform_ln_vocab']:.4f} |")
    A(f"| fresh attention LM at init | {lad['fresh_attention_init']:.4f} |")
    A(f"| fresh native mixer at init | {lad['fresh_native_mixer_init']:.4f} |")
    A(f"| trained source | {s['final_val']:.4f} |")
    A(f"| **converted, zero-shot** | **{z['val']:.4f}** |")
    A(f"| converted + zero-init mixer (attention-ablated control) | "
      f"{z['ablation_control_zero_init_mixer_val']:.4f} |")
    A("")
    A("Reading: the identity-init mixer makes each block compute "
      "`x + norm(x)` — the residual stream rescales and drifts out of the "
      "distribution the transplanted FFN/norm/head weights were trained "
      "for. The zero-shot model lands near *untrained* territory, and the "
      "zero-init ablation control shows how much of that is the identity "
      "insertion itself vs the loss of attention information.")
    A("")
    A("## 3. Recovered — brief finetune of the converted model")
    A("")
    A(f"- **{rec['steps']} steps** at lr {c['recovery_lr']}: val "
      f"{z['val']:.4f} → **{rec['val']:.4f}** nats "
      f"(ppl {rec['ppl']:.2f})")
    A(f"- **Recovery slope:** {rec['nats_recovered_per_100_steps']:.2f} "
      f"nats / 100 steps; gap vs source now "
      f"+{rec['gap_vs_source_nats']:.4f} nats")
    A("")
    A(curve_table(rec["curve"]))
    A("")
    A("## 4. Native — LightMixerDecoderModel from scratch, same budget")
    A("")
    A(f"- **Params:** {p['native_mixer']:,} "
      f"({(p['source_attention']-p['native_mixer'])/p['source_attention']*100:.1f}% "
      f"fewer than the attention source)")
    A(f"- **Final train loss:** {n['final_train']:.4f} nats")
    A(f"- **Final val loss:** {n['final_val']:.4f} nats → "
      f"**val ppl {n['val_ppl']:.2f}**")
    A(f"- Gap vs source: {n['gap_vs_source_nats']:+.4f} nats")
    A(f"- Throughput: {n['steps_per_second']:.2f} steps/s "
      f"({n['steps_per_second']/s['steps_per_second']:.2f}× the attention "
      f"model's — the FFT-heavy mixer dominates digital sim)")
    A("")
    A(curve_table(n["curve"]))
    A("")
    A("## 5. Generation samples (char level, 120 new tokens each)")
    A("")
    A("Source (greedy):")
    A("")
    A("    " + r["samples"]["source_greedy"].replace("\n", "\n    "))
    A("")
    A("Source (temperature 0.8):")
    A("")
    A("    " + r["samples"]["source_temp0.8"].replace("\n", "\n    "))
    A("")
    A("Native mixer (greedy):")
    A("")
    A("    " + r["samples"]["native_greedy"].replace("\n", "\n    "))
    A("")
    A("Native mixer (temperature 0.8):")
    A("")
    A("    " + r["samples"]["native_temp0.8"].replace("\n", "\n    "))
    A("")
    A("Source (greedy, `class ` prompt):")
    A("")
    A("    " + r["samples"]["source_greedy_class"].replace("\n", "\n    "))
    A("")
    A("Native mixer (greedy, `class ` prompt):")
    A("")
    A("    " + r["samples"]["native_greedy_class"].replace("\n", "\n    "))
    A("")
    A("### Parity checks (trained native model, greedy)")
    A("")
    A(f"- backend `fft` vs `mesh` greedy output identical: "
      f"**{r['parity']['fft_vs_mesh_greedy']}**")
    A(f"- generate vs generate_streaming (fft): "
      f"**{r['parity']['generate_vs_streaming_fft']}**")
    A(f"- generate vs generate_streaming (mesh): "
      f"**{r['parity']['generate_vs_streaming_mesh']}**")
    A("")
    A("## 6. Summary table")
    A("")
    A("| model | params | final train | val loss | val ppl | gap vs source |")
    A("|---|---:|---:|---:|---:|---:|")
    A(f"| source (attention) | {p['source_attention']:,} | "
      f"{s['final_train']:.4f} | {s['final_val']:.4f} | {s['val_ppl']:.2f} | — |")
    A(f"| converted, zero-shot | {p['converted_mixer']:,} | — | "
      f"{z['val']:.4f} | {z['ppl']:.2e} | +{z['gap_vs_source_nats']:.4f} |")
    A(f"| converted, recovered ({rec['steps']} steps) | {p['converted_mixer']:,} | "
      f"{rec['final_train']:.4f} | {rec['val']:.4f} | {rec['ppl']:.2f} | "
      f"+{rec['gap_vs_source_nats']:.4f} |")
    A(f"| native mixer (same budget) | {p['native_mixer']:,} | "
      f"{n['final_train']:.4f} | {n['final_val']:.4f} | {n['val_ppl']:.2f} | "
      f"{n['gap_vs_source_nats']:+.4f} |")
    A(f"| · control: attention-ablated (zero-init mixer, zero-shot) | "
      f"{p['converted_mixer']:,} | — | "
      f"{z['ablation_control_zero_init_mixer_val']:.4f} | "
      f"{math.exp(z['ablation_control_zero_init_mixer_val']):.2f} | "
      f"+{z['ablation_control_zero_init_mixer_val']-s['final_val']:.4f} |")
    A("")
    A("*(The verdict paragraph is appended after review of these numbers — "
      "see the end of this file.)*")
    A("")
    A("## Appendix A — deviations from the brief")
    A("")
    for d in r["deviations"]:
        A(f"- {d}")
    A("- `spectral-silicon`'s tiny-LM corpus (1,405-char Shakespeare excerpt) "
      "is too small for a seq_len-128 train/val split; its *approach* "
      "(char-level, vocab=observed, deterministic) is ported and the default "
      "corpus is deterministic local Python-stdlib source (offline, real "
      "structure). The excerpt remains available as "
      "`TinyCharCorpus(source='tiny-shakespeare')`.")
    A("- spectral-silicon's `get_batches` sampled x and y independently; "
      "ported as a single window with y = x shifted (the correct next-token "
      "target).")
    A("- All non-overlapping-window full val sweeps are the reported metric; "
      "mid-training evals use a 16-window subset for speed.")
    A("")
    A("## Appendix B — mixer training dynamics (module-4 evidence)")
    A("")
    A("Trained native model, per layer:")
    A("")
    A("| layer | mean abs weight | mean abs Re | mean abs Im | threshold mean | threshold max | modrelu bias |")
    A("|---:|---:|---:|---:|---:|---:|---:|")
    for key, v in r["mixer_dynamics"]["native"].items():
        A(f"| {key} | {v['weight_abs_mean']:.3f} | {v['weight_real_abs_mean']:.3f} "
          f"| {v['weight_imag_abs_mean']:.3f} | {v['threshold_mean']:.4f} "
          f"| {v['threshold_max']:.4f} | {v['modrelu_bias']:.4f} |")
    A("")
    if r.get("noise_stage_probe"):
        pr = r["noise_stage_probe"]
        A(f"Additive-noise stage probe (trained native, std {pr['noise_std']}, "
          f"{pr['max_windows']} val windows):")
        A("")
        A("| stage | val loss | Δ vs clean |")
        A("|---|---:|---:|")
        A(f"| clean | {pr['clean']:.4f} | — |")
        for stage in ("window_in", "spectrum", "mixed_window"):
            A(f"| `{stage}` | {pr[stage]:.4f} | {pr[stage]-pr['clean']:+.4f} |")
        A("")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
