"""Deny-by-default canonical path validation for preparation and training reads."""
from pathlib import Path
import os

from .provenance import TEST_SPLITS


def reject_evaluation_path(path):
    raw = str(path).replace("\\", "/")
    if any(part.casefold() in TEST_SPLITS for part in raw.split("/")):
        raise PermissionError("Evaluation path is forbidden for TRAIN processing")
    p = Path(path)
    for ancestor in (p, *p.parents):
        if ancestor.exists() and (ancestor.is_symlink() or getattr(ancestor, "is_junction", lambda:False)()):
            raise PermissionError("Links are forbidden for TRAIN processing")
    resolved = p.resolve()
    if any(part.casefold() in TEST_SPLITS for part in resolved.parts):
        raise PermissionError("Resolved evaluation path is forbidden")
    return resolved


def allowlisted_path(path, allowed_roots, must_exist=True):
    p = reject_evaluation_path(path)
    roots = [reject_evaluation_path(root) for root in allowed_roots]
    if not any(p == root or p.is_relative_to(root) for root in roots):
        raise PermissionError("Read outside explicit TRAIN source allowlist")
    if must_exist and not p.exists():
        raise FileNotFoundError(p.name)
    return p


def install_train_read_policy(read_roots, write_roots, runtime_roots=()):
    """Supplement OS mounts with a Python read/write allowlist; network is separate."""
    reads = tuple(reject_evaluation_path(p) for p in (*read_roots,*runtime_roots))
    writes = tuple(reject_evaluation_path(p) for p in write_roots)
    def guard(event, args):
        if event != "open" or not args or isinstance(args[0],int):
            return
        p = reject_evaluation_path(args[0])
        mode = args[1] if len(args)>1 else "r"
        flags = args[2] if len(args)>2 and isinstance(args[2],int) else 0
        writing = (isinstance(mode,str) and any(x in mode for x in "wax+")) or bool(flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
        permitted = writes if writing else reads+writes
        if not any(p == root or p.is_relative_to(root) for root in permitted):
            raise PermissionError("TRAIN process file access outside explicit allowlist")
    import sys
    sys.addaudithook(guard)
