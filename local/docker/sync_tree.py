"""Mirror a source tree into a persistent build cache by content.

Docker COPY keeps the build context's file times, and the BuildKit build cache
is shared by every checkout that builds this image. Ninja decides what to
rebuild from file times, so a file that differs between checkouts but is not
newer than its object would be skipped. Copying only files whose bytes changed
(which gives them a fresh time) and deleting files that disappeared makes the
cached build follow the content of the checkout being built.
"""
import filecmp
import os
import shutil
import sys
from pathlib import Path


def sync(source, target):
    copied = removed = 0
    target.mkdir(parents=True, exist_ok=True)
    wanted = set()
    for root, directories, files in os.walk(source):
        relative = Path(root).relative_to(source)
        directories[:] = [name for name in directories if name != "__pycache__"]
        directory = target / relative
        if directory.is_symlink() or (directory.exists() and not directory.is_dir()):
            directory.unlink()
        directory.mkdir(parents=True, exist_ok=True)
        for name in files:
            path = relative / name
            wanted.add(path)
            destination = target / path
            if destination.is_dir() and not destination.is_symlink():
                # A directory in the cache is a file in this checkout.
                shutil.rmtree(destination)
            if destination.is_file() and filecmp.cmp(source / path, destination, shallow=False):
                continue
            shutil.copyfile(source / path, destination)
            shutil.copymode(source / path, destination)
            copied += 1
    for root, directories, files in os.walk(target, topdown=False):
        relative = Path(root).relative_to(target)
        for name in files:
            if relative / name not in wanted:
                (Path(root) / name).unlink()
                removed += 1
        if relative != Path(".") and not (source / relative).is_dir():
            Path(root).rmdir()
    print(f"sync_tree: {copied} file(s) updated, {removed} removed", flush=True)


if __name__ == "__main__":
    sync(Path(sys.argv[1]), Path(sys.argv[2]))
