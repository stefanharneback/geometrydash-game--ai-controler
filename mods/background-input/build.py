import argparse
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the Windows x64 Dashbot Geode mod.")
    parser.add_argument("--zig", type=Path, default=Path("zig"), help="Path to Zig 0.15.2.")
    parser.add_argument("output", type=Path, help="New dashbot.background-input.geode file.")
    args = parser.parse_args()
    if args.output.name != "dashbot.background-input.geode" or args.output.exists():
        parser.error("output must be a new file named dashbot.background-input.geode")

    source = Path(__file__).resolve().parent
    with TemporaryDirectory() as work:
        library = Path(work) / "dashbot.background-input.dll"
        subprocess.run(
            [
                str(args.zig), "cc", "-target", "x86_64-windows-gnu", "-shared", "-O2",
                "-Wall", "-Wextra", "-o", str(library), str(source / "input.c"), "-luser32",
            ],
            check=True,
        )
        with ZipFile(args.output, "x", compression=ZIP_DEFLATED) as package:
            package.write(source / "mod.json", "mod.json")
            package.write(library, library.name)
    print(args.output)


if __name__ == "__main__":
    main()
