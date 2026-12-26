"""Local monochrome instrument. Example: python -m stfx_tessera.print_cli --out proof"""

import argparse
from dataclasses import fields
import json
from pathlib import Path
from PIL import Image
from .monochrome import MonochromeSettings, render_monochrome


def main():
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--image", type=Path, help="Omit for an autonomous field")
	parser.add_argument("--out", type=Path, required=True, help="New output directory")
	for item in fields(MonochromeSettings):
		options = dict(default=item.default)
		if item.type is bool:
			options["action"] = argparse.BooleanOptionalAction
		else:
			options["type"] = item.type
			if "choices" in item.metadata:
				options["choices"] = item.metadata["choices"]
			else:
				options["help"] = (
					f"{item.metadata['min']} to {item.metadata['max']}; default {item.default}"
				)
		parser.add_argument("--" + item.name.replace("_", "-"), **options)
	args = vars(parser.parse_args())
	out = args.pop("out")
	source = args.pop("image")
	if out.exists():
		parser.error(f"Choose a new output folder: {out} already exists")
	try:
		settings = MonochromeSettings(**args)
		if source:
			with Image.open(source) as image:
				result = render_monochrome(image, settings)
		else:
			result = render_monochrome(None, settings)
	except (ValueError, OSError) as exc:
		parser.error(str(exc))
	out.mkdir(parents=True, exist_ok=False)
	for name in ("monochrome", "parents", "divisions", "occupation", "interiors"):
		getattr(result, name).save(out / f"{name}.png")
	(out / "settings.json").write_text(
		json.dumps(result.metadata, indent="\t"), encoding="utf-8"
	)
	print(out.resolve())


if __name__ == "__main__":
	main()
