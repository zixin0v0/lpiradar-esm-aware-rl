from __future__ import annotations

import argparse
import json
from pathlib import Path

from lpiradar.utils.paths import RUNS_DIR, ensure_run_paths, latest_run_name


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _resolve_eval_run(run_name: str | None) -> str:
    if run_name:
        return run_name
    latest = latest_run_name()
    if latest is None:
        raise FileNotFoundError(f"No run found under: {RUNS_DIR}")
    return latest


def _resolve_target_model_path(run_paths, explicit_path: str | None) -> str | None:
    if explicit_path:
        return str(Path(explicit_path))
    default_path = run_paths.models / "target_recognizer.pth"
    if default_path.exists():
        return str(default_path)
    return None


def cmd_train_rl(args: argparse.Namespace) -> None:
    from lpiradar.power_mgmt.train import train_ppo

    run_paths = ensure_run_paths(args.run_name)
    result = train_ppo(
        run_paths=run_paths,
        max_episodes=args.max_episodes,
        max_steps=args.max_steps,
        update_timestep=args.update_timestep,
        eval_interval=args.eval_interval,
        test_episodes=args.test_episodes,
        seed=args.seed,
        max_grad_norm=args.max_grad_norm,
        target_model_path=args.target_model_path,
    )
    _write_json(run_paths.metrics / "train_summary.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def cmd_eval_rl(args: argparse.Namespace) -> None:
    from lpiradar.power_mgmt.eval import evaluate_policy

    run_name = _resolve_eval_run(args.run_name)
    run_paths = ensure_run_paths(run_name)
    target_model_path = _resolve_target_model_path(run_paths, args.target_model_path)

    result = evaluate_policy(
        run_paths=run_paths,
        ckpt=args.ckpt,
        eval_episodes=args.eval_episodes,
        seed=args.seed,
        target_model_path=target_model_path,
        max_steps=args.max_steps,
    )
    _write_json(run_paths.metrics / "eval_summary.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def cmd_gen_dataset(args: argparse.Namespace) -> None:
    from lpiradar.dataset.generate import generate_dataset

    run_paths = ensure_run_paths(args.run_name)
    dataset_path = run_paths.datasets / "lpi_dataset.h5"
    out = generate_dataset(
        num_per_class=args.num_per_class,
        snr_min=args.snr_min,
        snr_max=args.snr_max,
        output_path=dataset_path,
        output_size=args.image_size,
    )
    payload = {"dataset": str(out)}
    _write_json(run_paths.metrics / "dataset_summary.json", payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def cmd_verify_env(args: argparse.Namespace) -> None:
    from lpiradar.power_mgmt.verify import verify_env

    result = verify_env(max_steps=args.max_steps)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def cmd_profile_preprocess(args: argparse.Namespace) -> None:
    from lpiradar.preprocess.profile import profile_preprocess

    run_paths = ensure_run_paths(args.run_name)
    result = profile_preprocess(run_paths.metrics / "preprocess_profile.json")
    print(json.dumps(result, ensure_ascii=False, indent=2))


def cmd_test_signals(args: argparse.Namespace) -> None:
    from lpiradar.signal.visual_check import visual_check

    run_paths = ensure_run_paths(args.run_name)
    out_dir = run_paths.plots / "signals"
    paths = visual_check(snr_db=args.snr_db, output_dir=out_dir)
    payload = {"count": len(paths), "output_dir": str(out_dir)}
    _write_json(run_paths.metrics / "signal_visual_summary.json", payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def cmd_train_target_recog(args: argparse.Namespace) -> None:
    from lpiradar.recognition.target import train_target_recognizer

    run_paths = ensure_run_paths(args.run_name)
    model_path = Path(args.output_model) if args.output_model else (run_paths.models / "target_recognizer.pth")

    result = train_target_recognizer(
        output_path=model_path,
        num_per_class=args.num_per_class,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    _write_json(run_paths.metrics / "target_recog_train_summary.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def cmd_eval_target_recog(args: argparse.Namespace) -> None:
    from lpiradar.recognition.target import evaluate_target_recognizer

    run_name = _resolve_eval_run(args.run_name)
    run_paths = ensure_run_paths(run_name)
    model_path = Path(args.model_path) if args.model_path else (run_paths.models / "target_recognizer.pth")
    if not model_path.exists():
        raise FileNotFoundError(f"Target recognizer checkpoint not found: {model_path}")

    result = evaluate_target_recognizer(
        ckpt_path=model_path,
        num_per_class=args.num_per_class,
        seed=args.seed,
    )
    _write_json(run_paths.metrics / "target_recog_eval_summary.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LPI radar CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train-rl", help="Train PPO power-management policy")
    train.add_argument("--run-name", type=str, default=None)
    train.add_argument("--max-episodes", type=int, default=None)
    train.add_argument("--max-steps", type=int, default=None)
    train.add_argument("--update-timestep", type=int, default=None)
    train.add_argument("--eval-interval", type=int, default=50)
    train.add_argument("--test-episodes", type=int, default=10)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--max-grad-norm", type=float, default=0.5)
    train.add_argument("--target-model-path", type=str, default=None)
    train.set_defaults(func=cmd_train_rl)

    eval_p = sub.add_parser("eval-rl", help="Evaluate PPO policy")
    eval_p.add_argument("--run-name", type=str, default=None)
    eval_p.add_argument("--ckpt", type=str, default="best")
    eval_p.add_argument("--eval-episodes", type=int, default=10)
    eval_p.add_argument("--max-steps", type=int, default=None)
    eval_p.add_argument("--seed", type=int, default=42)
    eval_p.add_argument("--target-model-path", type=str, default=None)
    eval_p.set_defaults(func=cmd_eval_rl)

    ds = sub.add_parser("gen-dataset", help="Generate waveform dataset")
    ds.add_argument("--run-name", type=str, default=None)
    ds.add_argument("--num-per-class", type=int, default=100)
    ds.add_argument("--snr-min", type=float, default=-6.0)
    ds.add_argument("--snr-max", type=float, default=6.0)
    ds.add_argument("--image-size", type=int, default=224)
    ds.set_defaults(func=cmd_gen_dataset)

    verify = sub.add_parser("verify-env", help="Verify gym environment")
    verify.add_argument("--max-steps", type=int, default=10)
    verify.set_defaults(func=cmd_verify_env)

    prof = sub.add_parser("profile-preprocess", help="Profile preprocess pipeline")
    prof.add_argument("--run-name", type=str, default=None)
    prof.set_defaults(func=cmd_profile_preprocess)

    ts = sub.add_parser("test-signals", help="Generate signal visualization plots")
    ts.add_argument("--run-name", type=str, default=None)
    ts.add_argument("--snr-db", type=float, default=0.0)
    ts.set_defaults(func=cmd_test_signals)

    tr = sub.add_parser("train-target-recog", help="Train synthetic target recognition model")
    tr.add_argument("--run-name", type=str, default=None)
    tr.add_argument("--output-model", type=str, default=None)
    tr.add_argument("--num-per-class", type=int, default=4000)
    tr.add_argument("--epochs", type=int, default=30)
    tr.add_argument("--batch-size", type=int, default=256)
    tr.add_argument("--lr", type=float, default=1e-3)
    tr.add_argument("--val-ratio", type=float, default=0.2)
    tr.add_argument("--seed", type=int, default=42)
    tr.set_defaults(func=cmd_train_target_recog)

    er = sub.add_parser("eval-target-recog", help="Evaluate target recognition model")
    er.add_argument("--run-name", type=str, default=None)
    er.add_argument("--model-path", type=str, default=None)
    er.add_argument("--num-per-class", type=int, default=1000)
    er.add_argument("--seed", type=int, default=123)
    er.set_defaults(func=cmd_eval_target_recog)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
