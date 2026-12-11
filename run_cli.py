"""Command-line entry point. Exit code: 0 done, 2 failed quality, 1 usage/file error."""

import argparse
import json
import sys
from pathlib import Path

from qeeg import config, run_pipeline

DISCLAIMER = "For research and wellness use. Not a diagnosis. The treating doctor decides."


def print_summary(result):
    print(f"Status:      {result['status']}  (pipeline {result['pipeline_version']})")
    if (result["montage_mode"], result["min_duration_sec"]) != (
        config.DEFAULT_MONTAGE_MODE,
        config.DEFAULT_MIN_DURATION_SEC,
    ):
        print(
            f"NON-CLINICAL SETTINGS: montage {result['montage_mode']}, "
            f"minimum {result['min_duration_sec']:.0f} s"
        )
    if result["failure_reason"]:
        print(f"Re-record needed: {result['failure_reason']}")
    if result["quality_pct"] is not None:
        print(f"Quality:     {result['quality_pct']}% of epochs, {result['clean_seconds']:.0f} s clean")
    print(f"Bad channels: {', '.join(result['bad_channels']) or 'none'}")
    for warning in result["warnings"]:
        print(f"WARNING: {warning}")
    if result["measures"]:
        print(f"Reference:   {result['reference_status']}")
        bands = result["bands"] or {}
        for name, value in result["measures"].items():
            print(f"  {name:<26} {value:>9.4f}  {bands.get(name, '')}")
    print(DISCLAIMER)


def main(argv=None):
    parser = argparse.ArgumentParser(description="ANAVA qEEG analysis prototype")
    parser.add_argument("--input", required=True, help="path to an .edf or .bdf file")
    parser.add_argument("--condition", required=True, choices=["EC", "EO"])
    parser.add_argument("--visit", required=True, choices=["baseline", "followup"])
    parser.add_argument("--output", required=True, help="where to write the result JSON")
    parser.add_argument("--reference", help="optional healthy-adult reference statistics (JSON)")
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
    args = parser.parse_args(argv)

    try:
        reference = None
        if args.reference:
            reference = json.loads(Path(args.reference).read_text(encoding="utf-8"))
        result = run_pipeline(
            args.input,
            args.condition,
            args.visit,
            reference,
            montage_mode=args.montage_mode,
            min_duration_sec=args.min_duration,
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
