"""HVSR command line interfaces."""

from __future__ import annotations

import argparse


def register(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> argparse.ArgumentParser:
    parser = subparsers.add_parser(
        "hvsr",
        help="HVSR measurement and modelling workflows.",
        description="HVSR measurement and modelling workflows.",
    )
    parser.set_defaults(func=_print_help, parser=parser)

    hvsr_subparsers = parser.add_subparsers(dest="hvsr_command", metavar="<command>")
    _register_measure(hvsr_subparsers)
    return parser


def _register_measure(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    parser = subparsers.add_parser(
        "measure",
        help="Measure multi-day 3-component HVSR from SDS MiniSEED data via hvsrpy.",
        description=(
            "Read 3-component daily SDS MiniSEED waveforms, process with hvsrpy, "
            "aggregate across days, and write self-describing NetCDF and optional "
            "inversion .dat products."
        ),
    )
    parser.add_argument("-c", "--config-file", required=True, help="HVSR measure YAML config.")
    parser.add_argument(
        "--date",
        action="append",
        dest="dates",
        default=None,
        help="Specific UTC date (YYYY-MM-DD); repeatable.",
    )
    parser.add_argument(
        "--station",
        action="append",
        dest="stations",
        default=None,
        help="Station code (e.g. 2001 or WT.2001); repeatable.",
    )
    parser.add_argument("--max-workers", type=int, default=None, help="Parallel worker count.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        default=None,
        help="Overwrite existing output files.",
    )
    parser.set_defaults(func=_run_measure)


def _print_help(args: argparse.Namespace) -> int:
    args.parser.print_help()
    return 0


def _run_measure(args: argparse.Namespace) -> int:
    from seisforge.hvsr.measure import load_hvsr_measure_config, run_hvsr_measure

    config = load_hvsr_measure_config(args.config_file)
    summary = run_hvsr_measure(
        config,
        dates=args.dates,
        stations=args.stations,
        max_workers=args.max_workers,
        overwrite=args.overwrite,
    )
    print(
        f"Measured HVSR for {len(summary.results)} station(s) "
        f"({len(summary.failed_stations)} failed) -> {config.output.dir}"
    )
    for res in summary.results:
        print(
            f"  {res.station.network}.{res.station.station} "
            f"[{res.channels.label if res.channels else '?'}] "
            f"days={res.n_days_valid}/{res.n_days_attempted} "
            f"windows={res.n_windows_valid}/{res.n_windows_total} "
            f"f0={res.peak_frequency_hz:.3f} Hz (A0={res.peak_amplitude:.2f})"
        )
    if summary.failed_stations:
        for label, err in summary.failed_stations:
            print(f"  FAILED {label}: {err}")
    return 0 if summary.results else 1
