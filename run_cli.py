"""Command-line entry point. Exit code: 0 done, 2 failed quality, 1 usage/file error.

For research and wellness use. Not a diagnosis. The treating doctor decides.
"""

import argparse
import json
import sys
from pathlib import Path

from qeeg import config, run_pipeline
from qeeg.batch import discover_eeg_files, run_batch

DISCLAIMER = config.DISCLAIMER


def print_summary(result):
    print(f"Status:      {result['status']}  (pipeline {result['pipeline_version']})")
    if result.get("recording_id"):
        print(f"Recording:   {result['recording_id']}")
    if (result["montage_mode"], result["min_duration_sec"]) != (
        config.DEFAULT_MONTAGE_MODE,
        config.DEFAULT_MIN_DURATION_SEC,
    ):
        print(
            f"NON-CLINICAL SETTINGS: montage {result['montage_mode']}, "
            f"minimum {result['min_duration_sec']:.0f} s"
        )
    if result["failure_reason"]:
        print(result["failure_reason"])
    if result["quality_pct"] is not None:
        print(f"Quality:     {result['quality_pct']}% of epochs, {result['clean_seconds']:.0f} s clean")
    bad_names = ", ".join(result["bad_channel_names"]) or "none"
    print(f"Bad channels: {result['bad_channels']} ({bad_names})")
    for warning in result["warnings"]:
        print(f"WARNING: {warning}")
    if result["measures"]:
        print(f"Reference:   {result['reference_status']}")
        bands = result["bands"] or {}
        for name, value in result["measures"].items():
            formatted = f"{value:>9.4f}" if value is not None else f"{'N/A':>9}"
            band_label = bands.get(name) or ""
            print(f"  {name:<26} {formatted}  {band_label}")
    print(result["disclaimer"])


def main(argv=None):
    parser = argparse.ArgumentParser(description="ANAVA qEEG analysis prototype")
    parser.add_argument("--input", default=None, help="path to an .edf, .bdf, .nedf, or DSI-7 .csv file")
    parser.add_argument("--recording-id", default=None, help="optional recording UUID/identifier")
    parser.add_argument("--condition", default="EC", choices=list(config.VALID_CONDITIONS))
    parser.add_argument("--visit", default="baseline", choices=list(config.VALID_VISITS))
    parser.add_argument("--output", default=None, help="where to write the result JSON")
    parser.add_argument("--batch", default=None, help="directory of EEG files to process in batch mode")
    parser.add_argument("--out", default=None, help="CSV output path for --batch mode")
    parser.add_argument("--recursive", action="store_true", help="scan subdirectories in --batch mode")
    parser.add_argument(
        "--reference-json",
        "--reference",
        dest="reference_json",
        help="optional healthy-adult reference statistics (JSON)",
    )
    parser.add_argument(
        "--montage-mode",
        choices=list(config.MONTAGE_CHANNELS),
        default=config.DEFAULT_MONTAGE_MODE,
        help="research_1010 is for research recordings only",
    )
    parser.add_argument(
        "--min-duration",
        type=float,
        default=config.DEFAULT_MIN_DURATION_SEC,
        help="minimum recording length in seconds (clinical runs: keep 240)",
    )
    parser.add_argument(
        "--notch-mode",
        choices=list(config.VALID_NOTCH_MODES),
        default=config.DEFAULT_NOTCH_MODE,
        help="mains notch mode: auto (default), 50, 60, or none",
    )
    parser.add_argument(
        "--artifact-repair",
        choices=list(config.VALID_ARTIFACT_REPAIR_METHODS),
        default=config.DEFAULT_ARTIFACT_REPAIR,
        help="optional artifact repair: none (default), ica, or autoreject",
    )
    args = parser.parse_args(argv)

    if args.batch:
        if not args.out:
            print("Error: --out <summary.csv> is required with --batch.", file=sys.stderr)
            return 1
        try:
            files = discover_eeg_files(args.batch, recursive=args.recursive)
            batch_res = run_batch(
                files,
                condition=args.condition,
                visit=args.visit,
                min_duration_sec=args.min_duration,
                notch_mode=args.notch_mode,
                artifact_repair=args.artifact_repair,
                montage_mode=args.montage_mode,
            )
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(batch_res["csv"], encoding="utf-8", newline="")
        except (OSError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        s = batch_res["summary"]
        print(f"Batch complete: {s['succeeded']}/{s['total']} succeeded, {s['failed']} failed -> {args.out}")
        print(config.DISCLAIMER)
        return 0

    if not args.input or not args.output:
        print("Error: --input and --output are required unless --batch is specified.", file=sys.stderr)
        return 1

    try:
        reference = None
        if args.reference_json:
            reference = json.loads(Path(args.reference_json).read_text(encoding="utf-8"))
        result = run_pipeline(
            args.input,
            condition=args.condition,
            visit=args.visit,
            reference_data=reference,
            montage_mode=args.montage_mode,
            min_duration_sec=args.min_duration,
            recording_id=args.recording_id,
            notch_mode=args.notch_mode,
            artifact_repair=args.artifact_repair,
        )
        Path(args.output).write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
        )
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print_summary(result)
    return 0 if result["status"] == "done" else 2


if __name__ == "__main__":
    sys.exit(main())
