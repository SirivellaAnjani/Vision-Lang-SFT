"""The pilot shakedown checks P1, P3, P4, P5, P6 (guide §5.1; thresholds D-093; track m3m4).

Each check is its own job with its own run folder (stage ``p1`` ... ``p6``; D-144) and writes
``p<N>_result.json`` with one PASS/FAIL (or FLAG, report only) per criterion. The script judges
mechanically; the user confirms the results in the D-092 sign-off.

    python -m vlsft.pchecks p1 --arm Bt          # untuned smoke, 5 V cases          (GPU)
    python -m vlsft.pchecks p3 --arm Bt          # mask + length audit, every R/V row  (CPU)
    python -m vlsft.pchecks p4 --arm Bt          # step-0 checks P4a/b/c + D-044 (a)   (GPU)
    python -m vlsft.pchecks p5 --arm Bt          # overfit 16, determinism (D-071/D-190) (GPU)
    python -m vlsft.pchecks p5 --arm A1 --steps 8 --phase xdet --det hf   # timing only, no judge
    python -m vlsft.pchecks p6 --arm Bt          # 50-step timed dry run + reload      (GPU)
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from vlsft import determinism, frozen, manifest, prompts, runs
from vlsft import model as M
from vlsft.config import override
from vlsft.data.text import model_input_text

REPO = Path(__file__).resolve().parents[2]
P4B_TOL = 1e-3  # D-093
P4C_FLAG_NATS = 5.0  # D-093 (flag only)
P5_STEPS, P5_LR, P5_N, P5_PASS = 300, 1.0e-4, 16, 15  # D-093
P6_STEPS, P6_N = 50, 20  # D-093
NATS_TO_BITS = 1.0 / math.log(2)
log = logging.getLogger("pchecks")


def say(msg: str) -> None:
    print(msg, flush=True)
    log.info(msg)


class Check:
    """A P-check job folder: manifest first, result file and STATUS at the end."""

    def __init__(
        self,
        cfg: Any,
        root: Path,
        *,
        tag: str,
        arm: str,
        seed: int,
        variant: str,
        inputs: Mapping[str, str],
        determinism: str,
        parent_run: str | None = None,
    ) -> None:
        self.cfg, self.tag = cfg, tag
        self.run_id = runs.build_run_id(
            phase="pilot", stage=tag, arm=arm, seed=seed, variant=variant, cfg6=cfg.cfg6()
        )
        self.folder = runs.create_job_folder(root / "runs", self.run_id)
        self.handler = manifest.setup_job_logging(self.folder)
        manifest.write_manifest(
            self.folder,
            cfg,
            run_id=self.run_id,
            repo=REPO,
            run_seed=seed,
            inputs_sha256=inputs,
            determinism=determinism,
            parent_run=parent_run,
        )
        self.result: dict[str, Any] = {"check": tag, "arm": arm, "criteria": {}, "info": {}}

    def crit(self, name: str, ok: bool, detail: Any, *, flag_only: bool = False) -> None:
        verdict = ("OK" if ok else "FLAG") if flag_only else ("PASS" if ok else "FAIL")
        self.result["criteria"][name] = {"verdict": verdict, "detail": detail}
        say(f"[{self.tag}] {verdict:4} {name}: {detail}")

    def run(self, body: Callable[[Check], None]) -> bool:
        try:
            body(self)
            fails = [k for k, v in self.result["criteria"].items() if v["verdict"] == "FAIL"]
            self.result["overall"] = "FAIL" if fails else "PASS"
            runs.set_status(self.folder, runs.DONE)
        except BaseException as e:
            self.result["overall"] = f"ERROR: {type(e).__name__}: {e}"
            runs.set_status(self.folder, f"failed: {type(e).__name__}: {e}".splitlines()[0][:300])
            raise
        finally:
            (self.folder / f"{self.tag}_result.json").write_text(
                json.dumps(self.result, indent=2, default=str) + "\n", encoding="utf-8"
            )
            manifest.finalize_manifest(self.folder, self.cfg)
            logging.getLogger().removeHandler(self.handler)
            self.handler.close()
        say(f"[{self.tag}] overall {self.result['overall']}  ({self.folder})")
        return self.result["overall"] == "PASS"


def is_english(text: str) -> bool:
    """D-093 P1 'non-empty English' as a mechanical proxy: has letters, >= 90% ASCII."""
    s = text.strip()
    return (
        bool(s) and any(ch.isalpha() for ch in s) and sum(ch.isascii() for ch in s) >= 0.9 * len(s)
    )


def pick_p5_cases(cases: Sequence[Any], n: int | None = None) -> list[Any]:
    """D-093: 16 training cases with distinct findings and impressions, 8 normal + 8 abnormal,
    taken in uid order (a fixed, documented rule; no random draw)."""
    n = P5_N if n is None else n
    seen_f: set[str] = set()
    seen_i: set[str] = set()
    picked = {True: [], False: []}
    for c in sorted(cases, key=lambda c: c.uid):
        if c.findings in seen_f or c.impression in seen_i or len(picked[c.label_normal]) >= n // 2:
            continue
        seen_f.add(c.findings)
        seen_i.add(c.impression)
        picked[c.label_normal].append(c)
    out = picked[True] + picked[False]
    if len(out) != n:
        raise SystemExit(f"P5 needs {n // 2} normal + {n // 2} abnormal distinct cases")
    return sorted(out, key=lambda c: c.uid)


def _free() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ----- P1: untuned smoke -----


def p1_body(
    chk: Check,
    *,
    model_dir: Path,
    cases: Sequence[Any],
    arm: str,
    seed: int,
    root: Path,
    inputs: Mapping[str, str],
    device: str,
    dtype: Any,
) -> None:
    from vlsft import generate as G

    cfg = chk.cfg
    proc = M.load_processor(model_dir, cfg)
    rows = M.make_rows(cases[:1], arm)
    text = G.render(proc, rows[0])
    print(f"[p1] rendered prompt of case {cases[0].uid}:\n{text}", flush=True)  # not logged
    (chk.folder / "p1_rendered_prompt.txt").write_text(text, encoding="utf-8")
    chk.crit("system message present", prompts.SYSTEM_TEXT in text, "SYSTEM_TEXT in the render")
    model = M.load_model(model_dir, dtype, device).eval()
    gen_folder, out = G.gen_job(
        cfg,
        root,
        arm=arm,
        seed=seed,
        phase="pilot",
        model=model,
        proc=proc,
        cases=cases,
        slice_="V",
        condition=rows[0]["input_condition"],
        variant="base-p1",
        inputs=inputs,
        parent_run=chk.run_id,
        checkpoint=None,
        device=device,
    )
    good = [is_english(r["output"]) for r in out]
    chk.crit(f"{len(out)}/{len(out)} non-empty English", all(good), [r["output"] for r in out])
    chk.result["info"]["gen_run"] = gen_folder.name


# ----- P3: mask and length audit -----


def p3_body(chk: Check, *, model_dir: Path, slices: Mapping[str, Sequence[Any]], arm: str) -> None:
    cfg = chk.cfg
    proc = M.load_processor(model_dir, cfg)
    coll = M.collator(proc)
    pad_id = proc.tokenizer.convert_tokens_to_ids(M.IMAGE_PAD)
    bad, image_bad, longest, examples = [], [], (0, None), []
    for name, cases in slices.items():
        for c, r in zip(cases, M.iter_rows(cases, arm), strict=True):
            batch = coll([M.RowDataset([r])[0]])
            ids, labels = batch["input_ids"][0], batch["labels"][0]
            sup = proc.tokenizer.decode(ids[labels != -100].tolist())
            want = model_input_text(c.impression) + prompts.TARGET_SUFFIX
            if sup != want:
                bad.append({"case": c.uid, "slice": name})
                print(f"[p3] case {c.uid}: got {sup!r}, want {want!r}", flush=True)
            n_pads = int((ids == pad_id).sum())
            if M.arm_has_image(arm):
                if n_pads != int(batch["image_grid_thw"].prod(-1).sum()) // 4:
                    image_bad.append(c.uid)
            elif n_pads or batch.get("pixel_values") is not None:
                image_bad.append(c.uid)
            if len(ids) > longest[0]:
                longest = (len(ids), c.uid)
            if len(examples) < 3:
                examples.append({"case": c.uid, "supervised": sup})  # printed, not saved
    n = sum(len(v) for v in slices.values())
    chk.crit(
        "supervised tokens == <impression><|im_end|>\\n in every row",
        not bad,
        f"{n - len(bad)}/{n} rows; first bad: {bad[:3]}",
    )
    chk.crit("0 truncated (every row ends <|im_end|>\\n; max_length None)", not bad, f"{len(bad)}")
    chk.crit(
        "image tokens per arm (A1: pads = grid/4; Bt: none)", not image_bad, f"bad {image_bad[:10]}"
    )
    chk.result["info"] |= {"longest_tokens": longest[0], "longest_case": longest[1], "n_rows": n}
    for e in examples:  # report text: to the screen only, never log.txt or a pushed file
        print(f"[p3] case {e['case']}: {e['supervised']!r}", flush=True)


# ----- P4: step-0 checks -----


def p4_body(
    chk: Check,
    *,
    model_dir: Path,
    r_cases: Sequence[Any],
    v_cases: Sequence[Any],
    arm: str,
    seed: int,
    device: str,
    dtype: Any,
    train_sum: bool,
) -> None:
    import transformers

    from vlsft import nll
    from vlsft.train import sft_args, steps_plan, trainer_class

    cfg = chk.cfg
    cuda = device == "cuda"
    proc = M.load_processor(model_dir, cfg)
    base = M.load_model(model_dir, dtype, device)
    if cfg.get("merger.train"):
        M.cast_merger_fp32(base)  # D-093: A1's reference is the base with the merger in fp32
    base.eval()
    expected = M.expected_trainable(base, cfg)
    ref = nll.per_case_nll(base, proc, M.iter_rows(v_cases, arm), device, amp=cuda)
    if train_sum:  # D-044 (a): base summed loss over the training impressions
        tr = nll.per_case_nll(base, proc, M.iter_rows(r_cases, arm), device, amp=cuda)
        nats = sum(x for x, _ in tr)
        chk.result["info"]["d044_base_train_sum"] = {
            "nats": nats,
            "bits": nats * NATS_TO_BITS,
            "target_tokens": sum(t for _, t in tr),
            "n_cases": len(tr),
        }
    Trainer, _, _ = trainer_class()
    transformers.set_seed(seed)  # the same LoRA init as the seed's training run (D-087)
    trainer = Trainer(
        model=base,
        args=sft_args(
            cfg,
            chk.folder,
            run_id=chk.run_id,
            seed=seed,
            plan=steps_plan(len(r_cases), cfg),
            has_eval=True,
            report_to=[],
            cuda=cuda,
        ),
        train_dataset=M.CaseDataset(r_cases, arm),
        eval_dataset=M.CaseDataset(v_cases, arm),
        processing_class=proc,
        peft_config=M.lora_config(cfg),
        merger_lr=cfg.get("merger.lr") if cfg.get("merger.train") else None,
        has_image=M.arm_has_image(arm),
        image_pad_id=proc.tokenizer.convert_tokens_to_ids(M.IMAGE_PAD),
    )
    rep = M.startup_asserts(trainer.model, cfg, expected)  # raises on a wrong count or wrapper
    chk.crit(
        "P4a trainable == formula",
        rep.trainable_count == expected,
        f"{rep.trainable_count:,} vs {expected:,}",
    )
    if model_dir.name == M.MODEL_NAME:
        chk.crit(
            f"P4a trainable == {M.EXPECTED_3B[arm]:,} (3B)",
            rep.trainable_count == M.EXPECTED_3B[arm],
            f"{rep.trainable_count:,}",
        )
    chk.crit(
        "bias none, no vision-tower trainable, merger wrapper per arm",
        True,
        {"wrappers": rep.n_wrappers, "merger_dtype": rep.merger_dtype},
    )
    with_adapter = nll.per_case_nll(
        trainer.model, proc, M.iter_rows(v_cases, arm), device, amp=cuda
    )
    l_ref, l_ad = nll.token_loss(ref), nll.token_loss(with_adapter)
    gaps = [abs(a[0] / a[1] - b[0] / b[1]) for a, b in zip(with_adapter, ref, strict=True)]
    chk.crit(
        "P4b |step-0 val loss - reference| < 1e-3 (all of V)",
        abs(l_ad - l_ref) < P4B_TOL,
        {
            "with_adapter": l_ad,
            "reference": l_ref,
            "gap": abs(l_ad - l_ref),
            "largest_per_case_gap": max(gaps),
        },
    )
    chk.crit(
        f"P4c step-0 val loss below {P4C_FLAG_NATS} nats",
        l_ad < P4C_FLAG_NATS,
        l_ad,
        flag_only=True,
    )
    ev = trainer.evaluate()["eval_loss"]
    ours = nll.batch_mean_loss(with_adapter, cfg.get("train.eval_batch"))
    chk.crit(
        "hook vs Trainer eval_loss (same batch-mean form)",
        abs(ev - ours) < P4B_TOL,
        {"trainer_eval_loss": ev, "hook_batch_mean": ours, "hook_token_avg": l_ad},
        flag_only=True,
    )


# ----- P5 and P6 share: train, then reload and generate -----


def _reload_and_generate(
    cfg: Any,
    root: Path,
    folder: Path,
    *,
    ckpt: str,
    model_dir: Path,
    cases: Sequence[Any],
    arm: str,
    seed: int,
    inputs: Mapping[str, str],
    device: str,
    dtype: Any,
) -> tuple[Any, list[dict], dict, Path]:
    from vlsft import generate as G

    model, info = M.load_trained(model_dir, folder / "checkpoints" / ckpt, cfg, dtype, device)
    proc = M.load_processor(model_dir, cfg)
    condition = "real" if M.arm_has_image(arm) else "no_image"
    gen_folder, rows = G.gen_job(
        cfg,
        root,
        arm=arm,
        seed=seed,
        phase="pilot",
        model=model,
        proc=proc,
        cases=cases,
        slice_="R" if folder.name.startswith("pilot-p5") else "V",
        condition=condition,
        variant=f"{'img' if condition == 'real' else 'noimg'}-c{ckpt.split('-')[-1]}",
        inputs=inputs,
        parent_run=folder.name,
        checkpoint=ckpt,
        device=device,
        extra=info,
    )
    return model, rows, info, gen_folder


def p5_judge(chk: Check, cases: Sequence[Any], rows: Sequence[Mapping[str, Any]]) -> None:
    exact = [
        model_input_text(r["output"]) == model_input_text(c.impression)
        for c, r in zip(cases, rows, strict=True)
    ]
    chk.crit(
        f">= {P5_PASS}/{len(cases)} exact greedy outputs (whitespace-normalised, D-104)",
        sum(exact) >= P5_PASS,
        f"{sum(exact)}/{len(cases)}",
    )
    chk.result["info"]["misses"] = [
        {"case": c.uid, "got": r["output"]}
        for c, r, ok in zip(cases, rows, exact, strict=True)
        if not ok
    ]


def same_tokens(a: Sequence[Mapping[str, Any]], b: Sequence[Mapping[str, Any]]) -> int:
    return sum(
        x["output"] == y["output"] and x["n_new_tokens"] == y["n_new_tokens"]
        for x, y in zip(a, b, strict=True)
    )


def adapter_state(model: Any) -> dict[str, Any]:
    """Every trained tensor (LoRA + A1's merger copy), cloned to the CPU."""
    return {
        n: p.detach().cpu().clone()
        for n, p in model.named_parameters()
        if "lora_" in n or ".merger.modules_to_save." in n
    }


def states_equal(a: Mapping[str, Any], b: Mapping[str, Any]) -> list[str]:
    import torch

    if set(a) != set(b):
        return [f"names differ: {sorted(set(a) ^ set(b))[:5]}"]
    return [k for k in a if a[k].dtype != b[k].dtype or not torch.equal(a[k], b[k])]


# ----- CLI -----


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m vlsft.pchecks", description=__doc__.splitlines()[0])
    p.add_argument("check", choices=("p1", "p3", "p4", "p5", "p6"))
    p.add_argument("--arm", choices=("Bt", "A1"), required=True)
    p.add_argument("--seed", type=int, default=None, help="default: seeds.pilot[1] (9000)")
    p.add_argument("--server-root", type=Path, default=None)
    p.add_argument("--no-train-sum", action="store_true", help="P4: skip D-044 (a)")
    p.add_argument("--warn-only", action="store_true", help="P5: deterministic algos warn only")
    p.add_argument("--det", choices=determinism.MODES, default=None, help="P5; default lean, D-190")
    p.add_argument("--steps", type=int, default=None, help="P5 timing only: N steps, no judge")
    p.add_argument("--phase", default="pilot", help="P5 timing only: an x<tag> phase, e.g. xdet")
    p.add_argument("--no-wandb", action="store_true")
    a = p.parse_args(argv)
    if a.check != "p5" and (a.det or a.steps is not None or a.phase != "pilot"):
        p.error("--det, --steps and --phase apply to p5 only")
    if (a.steps is not None) != (a.phase != "pilot"):
        p.error("a timing run needs both --steps N and an x<tag> --phase (never the pilot phase)")
    if a.steps is not None and (a.steps < 1 or not a.phase.startswith("x")):
        p.error("--steps must be >= 1 and --phase an x<tag> phase (code/CLAUDE.md run IDs)")

    det_desc = None
    if a.check == "p5":  # D-071: before anything touches CUDA
        seed0 = 9000 if a.seed is None else a.seed
        det_desc = determinism.enable(
            seed0, warn_only=a.warn_only, mode=a.det or determinism.DEFAULT
        )

    import torch

    from vlsft.train import load_cfg, require_one_gpu

    cfg = load_cfg(a.arm)
    seed = a.seed if a.seed is not None else cfg.get("seeds.pilot")[1]  # D-087: LR checks use 9000
    root = a.server_root or Path(cfg.get("paths.server_root"))
    model_dir = root / "models" / M.MODEL_NAME
    device, dtype = "cuda", torch.bfloat16
    if a.check != "p3":
        require_one_gpu()
        frozen.verify_model(model_dir, M.sha_file_of(model_dir))
    slices, inputs = M.load_cases(cfg, root, ["R", "V"])
    if a.check != "p3":
        inputs = {
            **inputs,
            M.sha_file_of(model_dir).name: frozen.sha256_file(M.sha_file_of(model_dir)),
        }
    det = "set_seed only (D-071)"

    if a.check == "p1":
        chk = Check(
            cfg,
            root,
            tag="p1",
            arm=a.arm,
            seed=seed,
            variant="base",
            inputs=inputs,
            determinism=det,
        )
        ok = chk.run(
            lambda c: p1_body(
                c,
                model_dir=model_dir,
                cases=slices["V"][:5],
                arm=a.arm,
                seed=seed,
                root=root,
                inputs=inputs,
                device=device,
                dtype=dtype,
            )
        )
    elif a.check == "p3":
        chk = Check(
            cfg,
            root,
            tag="p3",
            arm=a.arm,
            seed=seed,
            variant="mask",
            inputs=inputs,
            determinism="no randomness",
        )
        ok = chk.run(lambda c: p3_body(c, model_dir=model_dir, slices=slices, arm=a.arm))
    elif a.check == "p4":
        chk = Check(
            cfg,
            root,
            tag="p4",
            arm=a.arm,
            seed=seed,
            variant="step0",
            inputs=inputs,
            determinism=det,
        )
        ok = chk.run(
            lambda c: p4_body(
                c,
                model_dir=model_dir,
                r_cases=slices["R"],
                v_cases=slices["V"],
                arm=a.arm,
                seed=seed,
                device=device,
                dtype=dtype,
                train_sum=not a.no_train_sum,
            )
        )
    else:
        ok = run_p5_p6(
            a.check,
            cfg,
            root,
            a.arm,
            seed,
            model_dir=model_dir,
            slices=slices,
            inputs=inputs,
            report_to=[] if a.no_wandb else list(cfg.get("tracking.report_to")),
            warn_only=a.warn_only,
            device=device,
            dtype=dtype,
            det_mode=a.det or determinism.DEFAULT,
            det_desc=det_desc,
            steps=a.steps,
            phase=a.phase,
        )
    return 0 if ok else 1


def run_p5_p6(
    check: str,
    cfg: Any,
    root: Path,
    arm: str,
    seed: int,
    *,
    model_dir: Path,
    slices: Mapping[str, Sequence[Any]],
    inputs: Mapping[str, str],
    report_to: Sequence[str],
    warn_only: bool,
    device: str,
    dtype: Any,
    det_mode: str = determinism.DEFAULT,
    det_desc: str | None = None,
    steps: int | None = None,
    phase: str = "pilot",
) -> bool:
    """P5: overfit 16 (D-093, D-071/D-190). P6: 50 real steps, then reload (D-093).

    ``steps`` (P5 only, with an ``x<tag>`` phase): a timing run of the P5 recipe for that many
    steps; training only, no generation and no judge (research/p5_determinism_speed_choice.md §8).
    """
    from vlsft import generate as G
    from vlsft.train import train_job

    if check == "p5":
        for key, value in (
            ("optim.lr", P5_LR),
            ("sched.type", "constant"),
            ("sched.warmup_steps", 0),
            ("lora.dropout", 0.0),
        ):
            override(cfg, key, value, "P5 per D-093")
        train_cases, eval_cases, gen_cases = pick_p5_cases(slices["R"]), None, None
        n_steps = steps or P5_STEPS
        plan = {
            "steps_per_epoch": math.ceil(P5_N / cfg.get("train.per_device_batch")),
            "save_steps": n_steps,
            "max_steps": n_steps,
        }
        det = det_desc or determinism.describe(det_mode, warn_only)
        variant = f"det{det_mode}" + (f"-t{steps}" if steps else "")
    else:
        train_cases, eval_cases = slices["R"], slices["V"]
        gen_cases = slices["V"][:P6_N]
        plan = {
            "steps_per_epoch": math.ceil(len(train_cases) / cfg.get("train.per_device_batch")),
            "save_steps": P6_STEPS,
            "max_steps": P6_STEPS,
        }
        det = "set_seed only (D-071)"
        variant = "check"
    folder, summary, trainer = train_job(
        cfg,
        root,
        arm,
        seed,
        phase=phase,
        stage=check,
        variant=variant,
        model_dir=model_dir,
        train_cases=train_cases,
        eval_cases=eval_cases,
        inputs=inputs,
        plan=plan,
        report_to=report_to,
        device=device,
        dtype=dtype,
        determinism=det,
        keep_trainer=check == "p6",
    )
    if steps:  # timing only: no generation, no judge
        med, wall = summary.get("sec_per_step_median_after_3"), summary.get("sec_per_step_wall")
        say(
            f"[p5 timing] {steps} steps, {det}: s/step median after 3 {med}, wall {wall} ({folder})"
        )
        return True
    chk = Check(
        cfg,
        root,
        tag=f"{check}judge",
        arm=arm,
        seed=seed,
        variant="judge",
        inputs=inputs,
        determinism=det,
        parent_run=folder.name,
    )
    ckpt = f"checkpoint-{plan['max_steps']}"

    def body(c: Check) -> None:
        c.result["info"]["train_run"] = folder.name
        c.result["info"]["train_summary"] = summary
        if check == "p5":
            _, rows, info, gen = _reload_and_generate(
                cfg,
                root,
                folder,
                ckpt=ckpt,
                model_dir=model_dir,
                cases=train_cases,
                arm=arm,
                seed=seed,
                inputs=inputs,
                device=device,
                dtype=dtype,
            )
            c.result["info"] |= {
                "gen_run": gen.name,
                "merger_restore": info,
                "loss_first": summary["loss_first"],
                "loss_last": summary["loss_last"],
                "case_ids": [x.uid for x in train_cases],
            }
            p5_judge(c, train_cases, rows)
            return
        # P6: in-memory outputs and tensors first, then a fresh reload from the checkpoint
        model = trainer.model.eval()
        proc = M.load_processor(model_dir, cfg)
        dec = G.decoding(cfg)
        amp = bool(cfg.get("generation.autocast_bf16"))
        condition = "real" if M.arm_has_image(arm) else "no_image"
        before = G.generate(
            model, proc, M.iter_rows(gen_cases, arm, condition), device, dec, amp=amp
        )
        live = adapter_state(model)
        trainer.model = None
        del model
        _free()
        reloaded, rows, info, gen = _reload_and_generate(
            cfg,
            root,
            folder,
            ckpt=ckpt,
            model_dir=model_dir,
            cases=gen_cases,
            arm=arm,
            seed=seed,
            inputs=inputs,
            device=device,
            dtype=dtype,
        )
        same = sum(
            b["output"] == r["output"] and len(b["ids"]) == r["n_new_tokens"]
            for b, r in zip(before, rows, strict=True)
        )
        diff = states_equal(live, adapter_state(reloaded))
        g = summary["first_step_grads"]
        c.result["info"] |= {"gen_run": gen.name, "merger_restore": info}
        c.crit(
            f"{P6_N}/{P6_N} identical greedy outputs after reload (batch 1)",
            same == P6_N,
            f"{same}/{P6_N}",
        )
        c.crit("trained tensors equal after reload (bitwise, dtype)", not diff, diff[:5])
        c.crit("no NaN (train loss finite)", summary["loss_finite"], summary["loss_last"])
        c.crit(
            "LoRA gets gradients; vision tower none",
            g["lora_grad_not_none"] == g["lora_total"]
            and g["lora_grad_nonzero"] > 0
            and g["vision_with_grad"] == 0,
            g,
        )
        if M.arm_has_image(arm):
            c.crit(
                "A1 merger copy has gradients and moved (fp32)",
                g["merger_with_grad"] == g["merger_total"] > 0
                and summary.get("merger_max_change", 0) > 0,
                {k: summary.get(k) for k in ("merger_max_change", "merger_frac_changed")},
            )
        else:
            c.crit("Bt has no merger copy", g["merger_total"] == 0, g)
        c.result["info"] |= {
            k: summary.get(k)
            for k in (
                "sec_per_step_median_after_3",
                "sec_per_step_wall",
                "peak_allocated_gib",
                "peak_reserved_gib",
                "grad_norm_p90",
                "clipped_share",
                "eval_loss",
            )
        }

    return chk.run(body)


if __name__ == "__main__":
    sys.exit(main())
