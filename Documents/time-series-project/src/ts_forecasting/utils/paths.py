from pathlib import Path


def create_unique_dir(root, name):
    """Atomically create root/name, or root/name_2, name_3... if taken."""
    base = Path(root)
    base.mkdir(parents=True, exist_ok=True)
    n = 1
    while True:
        folder = base / (name if n == 1 else f"{name}_{n}")
        try:
            folder.mkdir()
            return folder
        except FileExistsError:
            n += 1


def reserve_unique_file(path):
    """Atomically create an empty file at path (or path_2, path_3...)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 1
    while True:
        target = path.with_name(f"{path.stem}{'' if n == 1 else f'_{n}'}{path.suffix}")
        try:
            target.open("x").close()
            return target
        except FileExistsError:
            n += 1
