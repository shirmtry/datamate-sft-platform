"""Durable one-time Docker build authorization; no build command is implicit."""
import json
import os
from pathlib import Path

from .gates import release_gate
from .provenance import canonical,file_sha


def reserve_build(acceptance_path,freeze_path,ledger,expected_acceptance_sha256):
    if file_sha(acceptance_path)!=expected_acceptance_sha256:
        raise ValueError("Verified acceptance manifest hash mismatch")
    acceptance=json.loads(Path(acceptance_path).read_text(encoding='utf-8'))
    release_gate(acceptance)
    freeze=json.loads(Path(freeze_path).read_text(encoding='utf-8'))
    if freeze.get('status')!='PASSED' or freeze.get('model_sha256')!=acceptance['frozen_model_sha256']:
        raise ValueError("Final model freeze is missing or invalid")
    if file_sha(freeze_path)!=acceptance.get('freeze_manifest_sha256'):
        raise ValueError("Acceptance does not bind final model freeze")
    path=Path(ledger);path.parent.mkdir(parents=True,exist_ok=True)
    try:fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    except FileExistsError:raise RuntimeError("One Docker build already reserved or attempted") from None
    with os.fdopen(fd,'w',encoding='utf-8') as stream:
        stream.write(canonical({'status':'NOT RUN','build_attempt_reserved':True,'maximum_builds':1,
                                'acceptance_sha256':expected_acceptance_sha256,'model_sha256':freeze['model_sha256']}))
        stream.flush();os.fsync(stream.fileno())
    return path
