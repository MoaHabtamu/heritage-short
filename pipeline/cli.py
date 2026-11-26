"""Main CLI entrypoint for the Heritage Short pipeline."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from pipeline.cache import (
    DEFAULT_MANIFEST_PATH,
    Manifest,
    build_plan,
    format_plan_table,
    save_plan_artifact,
)
from pipeline.contract import ContractError, ROOT_DIR, validate_storyboard
from pipeline.costs import estimate_list_usd, generate_costs_md
from pipeline.providers.gemini import generate_tts_wav, transcribe_audio
from pipeline.runlog import DEFAULT_RUNS_PATH, RunLogger
from pipeline.stages.assemble import run_assemble, run_radio_cut
from pipeline.stages.keyframes import generate_character_sheets, run_keyframes
from pipeline.stages.music import run_music
from pipeline.stages.narration import run_narration
from pipeline.stages.script import draft_storyboard_from_notes, run_smoke_tests
from pipeline.stages.shots import run_shots


def _levenshtein(seq_a: list[str] | str, seq_b: list[str] | str) -> int:
    prev = list(range(len(seq_b) + 1))
    for i, ca in enumerate(seq_a, start=1):
        curr = [i] + [0] * len(seq_b)
        for j, cb in enumerate(seq_b, start=1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def _strip_punct(text: str) -> str:
    import re

    return re.sub(r"[.,!?;:\"'—\-፣።፤፥፦፧፨]+", " ", text).strip().lower()


def _cer(ref: str, hyp: str, *, strip_punct: bool = False) -> float:
    """Compute Character Error Rate (Levenshtein distance / len(ref)) for ceiling TTS audit."""
    r = _strip_punct(ref) if strip_punct else ref
    h = _strip_punct(hyp) if strip_punct else hyp
    a = "".join(r.split())
    b = "".join(h.split())
    if not a:
        return 0.0 if not b else 1.0
    return round(_levenshtein(a, b) / len(a), 4)


def _wer(ref: str, hyp: str) -> float:
    """Compute punctuation-stripped Word Error Rate for cross-script ceiling comparison."""
    a = _strip_punct(ref).split()
    b = _strip_punct(hyp).split()
    if not a:
        return 0.0 if not b else 1.0
    return round(_levenshtein(a, b) / len(a), 4)


def main(argv: list[str] | None = None) -> int:
    load_dotenv(ROOT_DIR / ".env")
    parser = argparse.ArgumentParser(prog="heritage", description="Heritage Short reproducible film pipeline")
    sub = parser.add_subparsers(dest="cmd", required=True)

    # validate
    p_val = sub.add_parser("validate", help="Validate storyboard.json against schema and semantic rules")
    p_val.add_argument("--storyboard", type=Path, default=ROOT_DIR / "storyboard.json")
    p_val.add_argument("--check-files", action="store_true")

    # plan
    p_plan = sub.add_parser("plan", help="Show cache HIT/MISS/FALLBACK table without running models")
    p_plan.add_argument("--storyboard", type=Path, default=ROOT_DIR / "storyboard.json")
    p_plan.add_argument("--gpu-executor", default="auto", choices=["auto", "kaggle", "manual", "kenburns"])

    # smoke
    p_smoke = sub.add_parser("smoke", help="Run 1 minimal call per configured provider and log to runs.jsonl")
    p_smoke.add_argument("--storyboard", type=Path, default=ROOT_DIR / "storyboard.json")

    # script
    p_scr = sub.add_parser("script", help="Draft a validated storyboard.json from story notes via Gemini Flash")
    p_scr.add_argument("--notes", type=Path, required=True, help="Path to plain-text story notes")
    p_scr.add_argument("--language", default="am-ET")
    p_scr.add_argument("--language-name", default="Amharic")
    p_scr.add_argument("--audience", required=True)
    p_scr.add_argument("--intent", required=True)
    p_scr.add_argument("--out", type=Path, default=ROOT_DIR / "storyboard.draft.json")

    # character-sheet
    p_cs = sub.add_parser("character-sheet", help="Generate candidate character reference sheets")
    p_cs.add_argument("--storyboard", type=Path, default=ROOT_DIR / "storyboard.json")
    p_cs.add_argument("--candidates", type=int, default=4)

    # radio-cut
    p_rad = sub.add_parser("radio-cut", help="Generate narration + placeholder music radio cut for User Test #1")
    p_rad.add_argument("--storyboard", type=Path, default=ROOT_DIR / "storyboard.json")
    p_rad.add_argument("--offline", action="store_true")

    # film
    p_film = sub.add_parser("film", help="Run the full pipeline end-to-end (with caching)")
    p_film.add_argument("--storyboard", type=Path, default=ROOT_DIR / "storyboard.json")
    p_film.add_argument("--gpu-executor", default="auto", choices=["auto", "kaggle", "manual", "kenburns"])
    p_film.add_argument("--offline", action="store_true")
    p_film.add_argument("--force", default="", help="Comma-separated stages to force-regenerate, or 'all'")

    # stage
    p_st = sub.add_parser("stage", help="Run a single pipeline stage")
    p_st.add_argument("name", choices=["narration", "keyframes", "shots", "music", "assemble"])
    p_st.add_argument("--storyboard", type=Path, default=ROOT_DIR / "storyboard.json")
    p_st.add_argument("--gpu-executor", default="auto", choices=["auto", "kaggle", "manual", "kenburns"])
    p_st.add_argument("--only", default="", help="Comma-separated shot IDs (e.g. s03,s05)")
    p_st.add_argument("--force", action="store_true")
    p_st.add_argument("--offline", action="store_true")

    # costs
    p_cost = sub.add_parser("costs", help="Aggregate runs.jsonl into COSTS.md")
    p_cost.add_argument("--runs", type=Path, default=DEFAULT_RUNS_PATH)
    p_cost.add_argument("--out", type=Path, default=ROOT_DIR / "COSTS.md")

    # ceiling-tts
    p_ceil = sub.add_parser("ceiling-tts", help="Run Ethiopian multilingual TTS -> ASR round-trip audit")
    p_ceil.add_argument("--lang", required=True, help="BCP 47 code (e.g. am-ET, om-ET, ti-ET)")
    p_ceil.add_argument("--lang-name", required=True, help="Human name (e.g. Amharic, Afaan Oromo, Tigrinya)")
    p_ceil.add_argument("--text", required=True, help="Test sentence in target language")
    p_ceil.add_argument("--voice", default="Charon")
    p_ceil.add_argument("--model", default="gemini-3.8-flash-tts")

    args = parser.parse_args(argv)
    base_dir = ROOT_DIR

    try:
        if args.cmd == "validate":
            measured: dict[str, float] | None = None
            if DEFAULT_MANIFEST_PATH.exists():
                m = Manifest(DEFAULT_MANIFEST_PATH, base_dir=base_dir)
                raw_sb = json.loads(args.storyboard.read_text(encoding="utf-8"))
                from pipeline.cache import key_for_narration

                measured_map: dict[str, float] = {}
                for sh in raw_sb.get("shots", []):
                    sid = sh.get("id")
                    if sid and sh.get("narration", {}).get("text", "").strip():
                        try:
                            ck = key_for_narration(raw_sb, sh)
                            if m.is_hit("narration", sid, ck):
                                ent = m.get("narration", sid) or {}
                                dur = ent.get("extra", {}).get("duration_s")
                                if dur:
                                    measured_map[sid] = float(dur)
                        except Exception:
                            pass
                if measured_map:
                    measured = measured_map
            sb = validate_storyboard(
                args.storyboard,
                check_files=args.check_files,
                measured_narration_durations=measured,
            )
            total_s = sum(float(s["duration_s"]) for s in sb["shots"]) + float(sb["end_card"]["duration_s"])
            print(
                f"OK: {args.storyboard} valid ({len(sb['shots'])} shots, "
                f"{total_s:.1f}s total incl. {sb['end_card']['duration_s']}s end card)"
            )
            return 0

        if args.cmd == "plan":
            sb = validate_storyboard(args.storyboard)
            manifest = Manifest(DEFAULT_MANIFEST_PATH, base_dir=base_dir)
            rows = build_plan(sb, manifest, gpu_executor=args.gpu_executor, base_dir=base_dir)
            print(format_plan_table(rows))
            return 0

        if args.cmd == "smoke":
            logger = RunLogger(DEFAULT_RUNS_PATH, base_dir=base_dir)
            sb_opt = validate_storyboard(args.storyboard) if args.storyboard.exists() else None
            res = run_smoke_tests(logger, base_dir=base_dir, sb=sb_opt)
            print(json.dumps(res, indent=2, ensure_ascii=False))
            any_err = any(isinstance(v, dict) and v.get("status") in ("error", "invalid_image") for v in res.values())
            return 1 if any_err else 0

        if args.cmd == "script":
            logger = RunLogger(DEFAULT_RUNS_PATH, base_dir=base_dir)
            notes_text = args.notes.read_text(encoding="utf-8")
            out_path = draft_storyboard_from_notes(
                story_notes=notes_text,
                language=args.language,
                language_name=args.language_name,
                audience=args.audience,
                intent=args.intent,
                out_path=args.out,
                logger=logger,
            )
            validate_storyboard(out_path)
            print(f"Drafted and validated storyboard: {out_path}")
            return 0

        if args.cmd == "character-sheet":
            sb = validate_storyboard(args.storyboard)
            logger = RunLogger(DEFAULT_RUNS_PATH)
            paths = generate_character_sheets(sb, logger, candidates=args.candidates, base_dir=base_dir)
            print(f"Generated {len(paths)} candidate sheets in refs/:")
            for p in paths:
                print(f"  - {p}")
            return 0

        if args.cmd == "radio-cut":
            sb = validate_storyboard(args.storyboard)
            manifest = Manifest(DEFAULT_MANIFEST_PATH, base_dir=base_dir)
            logger = RunLogger(DEFAULT_RUNS_PATH)
            run_narration(sb, manifest, logger, offline=args.offline, base_dir=base_dir)
            report = run_radio_cut(sb, manifest, base_dir=base_dir)
            print(json.dumps(report, indent=2))
            return 0

        if args.cmd == "film":
            sb = validate_storyboard(args.storyboard)
            manifest = Manifest(DEFAULT_MANIFEST_PATH, base_dir=base_dir)
            logger = RunLogger(DEFAULT_RUNS_PATH)
            force_set = {x.strip().lower() for x in args.force.split(",") if x.strip()}
            force_all = bool(force_set & {"all", "1", "true"})

            rows = build_plan(sb, manifest, gpu_executor=args.gpu_executor, base_dir=base_dir)
            print(format_plan_table(rows))
            save_plan_artifact(rows, logger.run_id, base_dir=base_dir)

            run_narration(
                sb, manifest, logger, force=force_all or ("narration" in force_set), offline=args.offline, base_dir=base_dir
            )
            run_keyframes(
                sb, manifest, logger, force=force_all or ("keyframes" in force_set), offline=args.offline, base_dir=base_dir
            )
            run_shots(
                sb,
                manifest,
                logger,
                gpu_executor=args.gpu_executor,
                force=force_all or ("shots" in force_set),
                offline=args.offline,
                base_dir=base_dir,
            )
            music_wav = run_music(
                sb,
                manifest,
                logger,
                gpu_executor=args.gpu_executor,
                force=force_all or ("music" in force_set),
                offline=args.offline,
                base_dir=base_dir,
            )
            report = run_assemble(sb, manifest, music_wav, run_id=logger.run_id, logger=logger, base_dir=base_dir)
            print(f"\nRun ID: {logger.run_id}")
            print(json.dumps(report["exports"], indent=2))
            return 0

        if args.cmd == "stage":
            sb = validate_storyboard(args.storyboard)
            manifest = Manifest(DEFAULT_MANIFEST_PATH, base_dir=base_dir)
            logger = RunLogger(DEFAULT_RUNS_PATH, base_dir=base_dir)
            rows = build_plan(sb, manifest, gpu_executor=args.gpu_executor, base_dir=base_dir)
            save_plan_artifact(rows, logger.run_id, base_dir=base_dir)
            only = {x.strip() for x in args.only.split(",") if x.strip()} or None
            if args.name == "narration":
                res = run_narration(sb, manifest, logger, only_shots=only, force=args.force, offline=args.offline, base_dir=base_dir)
                print(f"Narration ready ({len(res)} shots)")
            elif args.name == "keyframes":
                res = run_keyframes(sb, manifest, logger, only_shots=only, force=args.force, offline=args.offline, base_dir=base_dir)
                print(f"Keyframes ready ({len(res)} shots)")
            elif args.name == "shots":
                res = run_shots(
                    sb, manifest, logger, gpu_executor=args.gpu_executor, only_shots=only, force=args.force, offline=args.offline, base_dir=base_dir
                )
                print(f"Shots ready ({len(res)} shots)")
            elif args.name == "music":
                wav = run_music(sb, manifest, logger, gpu_executor=args.gpu_executor, force=args.force, offline=args.offline, base_dir=base_dir)
                print(f"Music ready: {wav}")
            elif args.name == "assemble":
                # Reuse existing cached score if present; never overwrite ACE-Step with drone
                wav = run_music(sb, manifest, logger, gpu_executor="kenburns", offline=True, base_dir=base_dir)
                rep = run_assemble(sb, manifest, wav, run_id=logger.run_id, logger=logger, base_dir=base_dir)
                print(json.dumps(rep["exports"], indent=2))
            return 0

        if args.cmd == "costs":
            generate_costs_md(args.runs, args.out)
            print(f"Wrote {args.out}")
            return 0

        if args.cmd == "ceiling-tts":
            logger = RunLogger(DEFAULT_RUNS_PATH, base_dir=base_dir)
            out_wav = base_dir / "outputs" / "ceiling" / f"tts_{args.lang}.wav"
            tmeta: dict[str, Any] | None = None
            try:
                try:
                    tmeta = generate_tts_wav(
                        args.text,
                        out_wav,
                        voice=args.voice,
                        language=args.lang,
                        language_name=args.lang_name,
                        model=args.model,
                    )
                except Exception as first_exc:
                    if args.model != "gemini-3.8-flash-lite-tts" and (
                        "quota" in str(first_exc).lower() or "429" in str(first_exc)
                    ):
                        logger.log(
                            stage="ceiling_tts",
                            shot_id=args.lang,
                            provider="google-ai-studio",
                            model=args.model,
                            executor="api",
                            params={"lang": args.lang, "voice": args.voice},
                            seed=None,
                            input_key=f"ceiling-{args.lang}",
                            attempt=1,
                            status="quota_fallback",
                            latency_ms=None,
                            error=str(first_exc),
                        )
                        tmeta = generate_tts_wav(
                            args.text,
                            out_wav,
                            voice=args.voice,
                            language=args.lang,
                            language_name=args.lang_name,
                            model="gemini-3.8-flash-lite-tts",
                        )
                    else:
                        raise
                logger.log(
                    stage="ceiling_tts",
                    shot_id=args.lang,
                    provider="google-ai-studio",
                    model=tmeta["model"],
                    executor="api",
                    params={"lang": args.lang, "lang_name": args.lang_name, "voice": args.voice},
                    seed=None,
                    input_key=f"ceiling-{args.lang}",
                    attempt=1,
                    status="ok",
                    latency_ms=tmeta["latency_ms"],
                    units=tmeta["units"],
                    list_usd=estimate_list_usd("google-ai-studio", tmeta["model"], tmeta["units"]),
                    outputs=[{"path": str(out_wav.relative_to(base_dir))}],
                )
            except Exception as exc:
                logger.log(
                    stage="ceiling_tts",
                    shot_id=args.lang,
                    provider="google-ai-studio",
                    model=args.model,
                    executor="api",
                    params={"lang": args.lang, "voice": args.voice},
                    seed=None,
                    input_key=f"ceiling-{args.lang}",
                    attempt=1,
                    status="error",
                    latency_ms=None,
                    error=str(exc),
                )
                raise

            try:
                transcript, ameta = transcribe_audio(out_wav, language_hint=args.lang_name)
                cer = _cer(args.text, transcript)
                cer_np = _cer(args.text, transcript, strip_punct=True)
                wer = _wer(args.text, transcript)
                logger.log(
                    stage="ceiling_asr",
                    shot_id=args.lang,
                    provider="google-ai-studio",
                    model=ameta["model"],
                    executor="api",
                    params={"lang": args.lang, "lang_name": args.lang_name},
                    seed=None,
                    input_key=f"ceiling-asr-{args.lang}",
                    attempt=1,
                    status="ok",
                    latency_ms=ameta["latency_ms"],
                    units=ameta.get("units", {}),
                    list_usd=estimate_list_usd("google-ai-studio", ameta["model"], ameta.get("units", {})),
                    outputs=[],
                    extra={"cer": cer, "cer_no_punct": cer_np, "wer": wer, "transcript": transcript},
                )
            except Exception as exc:
                logger.log(
                    stage="ceiling_asr",
                    shot_id=args.lang,
                    provider="google-ai-studio",
                    model=os.environ.get("GEMINI_ASR_MODEL", "gemini-3.5-flash-lite"),
                    executor="api",
                    params={"lang": args.lang, "lang_name": args.lang_name},
                    seed=None,
                    input_key=f"ceiling-asr-{args.lang}",
                    attempt=1,
                    status="error",
                    latency_ms=None,
                    error=str(exc),
                )
                raise

            result_row = {
                "lang": args.lang,
                "lang_name": args.lang_name,
                "tts_model": tmeta["model"],
                "asr_model": ameta["model"],
                "wav": str(out_wav.relative_to(base_dir)),
                "tts_ms": tmeta["latency_ms"],
                "asr_ms": ameta["latency_ms"],
                "reference": args.text,
                "transcript": transcript,
                "cer": cer,
                "cer_no_punct": cer_np,
                "wer": wer,
            }
            bench_json = base_dir / "outputs" / "ceiling" / "benchmark_results.json"
            existing = json.loads(bench_json.read_text(encoding="utf-8")) if bench_json.exists() else []
            existing = [r for r in existing if r.get("lang") != args.lang] + [result_row]
            bench_json.write_text(json.dumps(existing, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(json.dumps(result_row, indent=2, ensure_ascii=False))
            return 0

    except ContractError as exc:
        print(f"CONTRACT ERROR:\n{exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
