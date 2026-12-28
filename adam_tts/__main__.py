import argparse

from . import EFFECTS, synthesize, synthesize_station


def main(argv=None):
    parser = argparse.ArgumentParser(description="Generate ADAM TTS.")
    parser.add_argument("text", help="English text in quotes")
    parser.add_argument("-o", "--output", required=True,
                        help="Destination .wav, .bfstm or .blut file (selected by extension)")
    parser.add_argument("--blut", action="store_true", help="Write a matching .blut alongside .bfstm output")
    parser.add_argument("--speed", type=float, default=1, help="Speaking speed, 0.70 to 1.35 (default 1)")
    parser.add_argument("--pause", type=float, default=1, help="Pause length, 0.45 to 2 (default 1)")
    parser.add_argument("--effect", choices=EFFECTS, default="network")
    parser.add_argument("--rule", action="append", default=[], metavar="WORD=SOUNDS",
                        help='Pronunciation override, e.g. "ZDR=zee dee are". Repeat for more words.')
    parser.add_argument("--force", dest="overwrite", action="store_true", help="Replace existing output files")
    args = vars(parser.parse_args(argv))
    generate = synthesize_station if args.pop("blut") else synthesize
    rules = args.pop("rule")
    if any("=" not in item for item in rules):
        parser.error("Use --rule WORD=SOUNDS")
    try:
        generate(**args, rules=dict(item.split("=", 1) for item in rules))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
