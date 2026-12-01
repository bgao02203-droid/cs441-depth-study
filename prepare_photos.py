import argparse
from pathlib import Path

from project import open_image


def prepare(source, destination):
    source, destination = source.resolve(), destination.resolve()
    if not source.is_dir() or source == destination or source in destination.parents:
        raise ValueError("Choose an existing source folder and a separate output folder outside it")
    photos = sorted(path for path in source.rglob("*")
                    if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    if not photos:
        raise ValueError("No JPEG, PNG, or WebP photos were found")
    for path in photos:
        target = destination / path.relative_to(source)
        if target.exists():
            continue
        image = open_image(path)
        image.thumbnail((1280, 1280))
        target.parent.mkdir(parents=True, exist_ok=True)
        image.info.clear()
        image.save(target, quality=92)
        print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Make smaller, EXIF-free copies before annotation.")
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.destination)
