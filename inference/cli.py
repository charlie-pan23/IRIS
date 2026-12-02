"""Terminal guidance only; computation and errors remain reusable by other UIs."""
import argparse
from tools import IRISError, report_startup_error
from .pipeline import analyze_image, verify_installed_weights


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise IRISError("ARGUMENT_INVALID", "Invalid command-line arguments.", stage="arguments", details={"reason": message})


def main(argv=None) -> int:
    parser = _Parser(description="IRIS single colour fundus image analysis: DR grading and AutoMorph; core mode by default.")
    parser.add_argument("--verify-weights", action="store_true", help="Verify all 52 checkpoint hashes and exit; no image or CUDA is required")
    parser.add_argument("--image", help="Path to one image; prompts in the terminal when omitted")
    parser.add_argument("--config", default="config.json", help="Runtime configuration file inside IRIS")
    parser.add_argument("--mode", choices=("core", "full"), help="core: essential vessel results; full: additional artery/vein, disc/cup and regional measurements")
    parser.add_argument("--full", action="store_true", help="Run full AutoMorph analysis (equivalent to --mode full)")
    parser.add_argument("--device", help="CUDA device, e.g. cuda:0; this release requires CUDA")
    parser.add_argument("--pixel-size-mm", type=float, help="Known original-image mm/pixel; physical measurements are marked uncalibrated when omitted")
    try:
        args = parser.parse_args(argv)
        if args.verify_weights:
            if any(value is not None for value in (args.image, args.mode, args.device, args.pixel_size_mm)) or args.full:
                raise IRISError("ARGUMENT_INVALID", "--verify-weights accepts --config only; image-analysis options cannot be combined with it.", stage="arguments")
            result = verify_installed_weights(config_path=args.config)
            return 0 if result["status"] == "COMPLETED" else 1
        if args.full and args.mode == "core":
            raise IRISError("ARGUMENT_INVALID", "--full and --mode core cannot be used together.", stage="arguments")
        image = args.image
        if image is None:
            image = input("Enter the path to one colour fundus image: ").strip()
        image = image.strip().strip('"').strip("'")
        if not image:
            raise IRISError("INPUT_NOT_SELECTED", "No image was selected.", stage="input")
    except (Exception, KeyboardInterrupt) as error:
        report_startup_error(error, code=None if isinstance(error, IRISError) else "INPUT_CANCELLED",
                             message="Image input was cancelled by the user." if isinstance(error, (KeyboardInterrupt, EOFError)) else None)
        return 1
    result = analyze_image(image, config_path=args.config, mode="full" if args.full else args.mode,
                           device=args.device, pixel_size_mm=args.pixel_size_mm)
    return 0 if result["status"] == "COMPLETED" else 1
