"""Select rock muon tracks from ndlar_flow files and store them in a ROOT TTree.

Usage:
    python select_crossing_muons.py -i file1.hdf5 file2.hdf5 ... -o out.root
    python select_crossing_muons.py -i /path/to/*.hdf5 -o test.root --test
    python select_crossing_muons.py -i ... -o out.root --branches light_hits
    python select_crossing_muons.py -i ... -o out.root --mc              # simulation
    python select_crossing_muons.py -i ... -o out.root --beam-triggers   # data, beam triggers

By default the input is treated as data and only threshold triggers are kept.
"""
import argparse
import os
import sys

import h5py

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'source'))

from muon_selection import select_muon_tracks, get_data_products
from output_file import BRANCH_GROUPS, create_output_file

TEST_N_FILES = 1      # files processed in a test run
TEST_N_TRACKS = 100   # selected tracks per file kept in a test run


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('-i', '--input', nargs='+', required=True,
                        help='input flow (hdf5) files')
    parser.add_argument('-o', '--output', required=True,
                        help='output ROOT file (overwritten if it exists)')
    parser.add_argument('-t', '--test', action='store_true',
                        help=f'test run: only the first {TEST_N_FILES} file(s) '
                             f'and {TEST_N_TRACKS} selected tracks per file')
    parser.add_argument('-b', '--branches', nargs='+', choices=list(BRANCH_GROUPS),
                        default=list(BRANCH_GROUPS),
                        help='branch groups to store (default: all)')
    # MC has no trigger type, so the two options cannot be combined
    sample = parser.add_mutually_exclusive_group()
    sample.add_argument('--mc', action='store_true',
                        help='input files are simulation: no trigger selection is applied')
    sample.add_argument('--beam-triggers', action='store_true',
                        help='data only: keep beam triggers instead of threshold triggers')
    return parser.parse_args()


def main(input_files, output_file, test=False, branches=tuple(BRANCH_GROUPS),
         is_data=True, threshold_triggers=True):
    branches = list(branches)
    if is_data:
        print(f"Data: keeping {'threshold' if threshold_triggers else 'beam'} triggers")
    else:
        print('MC: no trigger selection')
    if test:
        input_files = input_files[:TEST_N_FILES]

    with create_output_file(output_file, branches, input_files) as tree:
        for ifile, file_name in enumerate(input_files):
            print(f'[{ifile + 1}/{len(input_files)}] {file_name}')
            try:
                with h5py.File(file_name, 'r') as f:
                    sel_track_idx, sel_light_idx, _ = select_muon_tracks(
                        f, is_data=is_data, threshold_triggers=threshold_triggers)
                    if test:
                        sel_track_idx = sel_track_idx[:TEST_N_TRACKS]
                        sel_light_idx = sel_light_idx[:TEST_N_TRACKS]
                    print(f'    {len(sel_track_idx)} selected tracks')
                    get_data_products(f, tree, branches, sel_track_idx, sel_light_idx, ifile)
            except (OSError, KeyError) as err:
                # unreadable file or missing dataset: skip it, keep the rest
                print(f'    skipped: {err!r}')

    print(f'Output written to {output_file}')


if __name__ == '__main__':
    args = parse_args()
    main(args.input, args.output, args.test, args.branches,
         is_data=not args.mc, threshold_triggers=not args.beam_triggers)
