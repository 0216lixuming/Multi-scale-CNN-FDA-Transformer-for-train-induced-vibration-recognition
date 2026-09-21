#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
setup_layout.py -- put the released files where the code expects to find them.

The entry points under `code/scripts/` resolve their inputs relative to
`<repo>/code`, so the data tree must be

    <repo>/code/outputs/revision_splits/window_bank.pkl
    <repo>/code/outputs/revision_splits/split_event_grouped.pkl
    <repo>/code/outputs/revision_splits/raw_signals/
    <repo>/code/outputs/revision_checkpoints/

This script creates that tree and copies the released partition manifest into
it. The window bank and the raw signals are not part of the release: they must
be supplied by the user (a synthetic bank can be generated with
`python make_synthetic_bank.py`).

Usage:
    python setup_layout.py
"""
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
TARGET = os.path.join(ROOT, 'code', 'outputs', 'revision_splits')

# Result directories the entry points under `code/scripts/` write into. They are
# created here so that no run fails merely because a directory is absent.
RESULT_SUBDIRS = (
    'dataset', 'event_grouped',
)


def main():
    os.makedirs(TARGET, exist_ok=True)
    os.makedirs(os.path.join(ROOT, 'code', 'outputs', 'revision_checkpoints'), exist_ok=True)
    res_root = os.path.join(ROOT, 'code', 'outputs', 'revision_results')
    for sub in RESULT_SUBDIRS:
        os.makedirs(os.path.join(res_root, sub), exist_ok=True)
    print('created %s' % TARGET)
    print('created outputs/revision_results/{%s}' % ','.join(RESULT_SUBDIRS))

    copied = 0
    src = os.path.join(ROOT, 'splits')
    if os.path.isdir(src):
        for fn in sorted(os.listdir(src)):
            s, d = os.path.join(src, fn), os.path.join(TARGET, fn)
            if os.path.isfile(s):
                shutil.copy2(s, d)
                print('  copied %-34s -> outputs/revision_splits/' % fn)
                copied += 1

    bank = os.path.join(TARGET, 'window_bank.pkl')
    split = os.path.join(TARGET, 'split_event_grouped.pkl')
    print()
    print('%-46s %s' % ('split_event_grouped.pkl', 'OK' if os.path.isfile(split) else 'MISSING'))
    print('%-46s %s' % ('window_bank.pkl',
                        'OK' if os.path.isfile(bank) else 'MISSING  <- not released'))
    if not os.path.isfile(bank):
        print()
        print('The window bank is not part of this release. To exercise the pipeline')
        print('without field data, generate a synthetic bank instead:')
        print()
        print('    python make_synthetic_bank.py')
        print('    python smoke_test.py')
        print()
        print('To run the full pipeline, place the field window bank at the path above.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
