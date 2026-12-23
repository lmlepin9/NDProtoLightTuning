"""Output ROOT file with the "tpc_muon" TTree, written with uproot (no PyROOT needed).

uproot needs every branch declared before the tree is created, so TreeWriter collects
branch declarations from the init functions and only creates the tree on the first write.

Usage:
    with create_output_file("out.root", ["muon_track", "light_hits"], input_files) as tree:
        for ...:
            tree.fill(file_index=0, muon_id=1, charge_event=7, crossed_tpc=3, total_length=48.2,
                      dE=95.1, direction=(dx, dy, dz),
                      start_position=(x0, y0, z0), end_position=(x1, y1, z1),
                      light_event=12, acl_tpc_hit=830.5, lcm_tpc_hit=410.2, clipped=False,
                      sum_hit=[dict(ADC=0, trap_type='ACL', sum=120.3, clipped=False, trap_num=2,
                                    n_hits=1, dropped_pe=0.),
                               ...])
    # or write many entries at once: tree.extend({"muon_id": ids, "direction": dirs_Nx3, ...})

Collections (e.g. sum_hit) hold a variable number of objects per entry. In the file each
field is a jagged branch "<name>_<field>" plus a counter "n<name>"; read them back as
objects with uproot + awkward:
    t = uproot.open("out.root")["tpc_muon"]
    hits = ak.zip({f: t[f"sum_hit_{f}"].array() for f in SUM_HIT_FIELDS})
    hits[0].sum, hits.trap_type == TRAP_TYPES['LCM'], ...
"""
import warnings

import awkward as ak
import numpy as np
import uproot

TREE_NAME = "tpc_muon"

VEC3 = np.dtype((np.float32, (3,)))  # x, y, z


class TreeWriter:
    """Buffered writer for one TTree: fill() entry by entry, written in chunks of ``chunk_size``."""

    def __init__(self, file, name, chunk_size=10000):
        self.file = file
        self.name = name
        self.chunk_size = chunk_size
        self.branch_types = {}   # plain branches: {name: numpy dtype}
        self.collections = {}    # {name: {field: numpy dtype}}
        self.encoders = {}       # {collection: {field: {label: code}}}
        self._tree = None
        self._buffer = {}
        self._n_buffered = 0

    @property
    def branch_names(self):
        return self.branch_types.keys() | self.collections.keys()

    def _check_new(self, names):
        if self._tree is not None:
            raise RuntimeError('cannot add branches after the tree has been written to')
        clash = set(names) & self.branch_names
        if clash:
            raise ValueError(f'branches already declared: {sorted(clash)}')

    def add_branches(self, branch_types):
        """Declare plain branches {name: numpy dtype}. Only possible before the first write."""
        self._check_new(branch_types)
        self.branch_types.update({k: np.dtype(v) for k, v in branch_types.items()})
        self._buffer.update({k: [] for k in branch_types})

    def add_collection(self, name, fields, encoders=None):
        """Declare a collection: a variable-length list of objects per entry.

        Args:
            name: collection name; stored as branches "n<name>" and "<name>_<field>".
            fields: {field: numpy dtype}.
            encoders: optional {field: {label: int code}}, so fill() can take labels
                      (e.g. trap_type='ACL') for a field stored as an int.
        """
        self._check_new([name])
        self.collections[name] = {k: np.dtype(v) for k, v in fields.items()}
        self.encoders[name] = encoders or {}
        self._buffer[name] = []

    def fill(self, entry=None, **values):
        """Add one entry, given as a dict and/or keyword arguments. Every branch must be set.

        A collection is given as a list of dicts (one per object), or as a dict of
        per-field sequences of equal length.
        """
        values = {**(entry or {}), **values}
        missing = self.branch_names - values.keys()
        extra = values.keys() - self.branch_names
        if missing or extra:
            raise KeyError(f'missing branches {sorted(missing)}, unknown branches {sorted(extra)}')
        for name, value in values.items():
            if name in self.collections:
                value = self._collection_columns(name, value)
            self._buffer[name].append(value)
        self._n_buffered += 1
        if self._n_buffered >= self.chunk_size:
            self.flush()

    def _collection_columns(self, name, objects):
        """One entry of a collection -> {field: 1D numpy array}."""
        fields = self.collections[name]
        if isinstance(objects, dict):
            columns = {f: objects[f] for f in fields}
        else:
            columns = {f: [obj[f] for obj in objects] for f in fields}
        out = {}
        for f, dtype in fields.items():
            column = columns[f]
            codes = self.encoders[name].get(f)
            if codes is not None:
                column = [codes[c] if isinstance(c, str) else c for c in column]
            out[f] = np.asarray(column, dtype=dtype).reshape(-1)
        lengths = {len(c) for c in out.values()}
        if len(lengths) > 1:
            raise ValueError(f'{name}: fields have different lengths')
        return out

    def _array(self, name, value):
        """Convert a batch of values to what uproot's extend expects."""
        if name in self.collections:
            fields = self.collections[name]
            if isinstance(value, list):  # buffered entries: list of {field: 1D array}
                counts = [len(next(iter(e.values()))) for e in value]
                flat = {f: np.concatenate([e[f] for e in value]) if value else np.zeros(0, dt)
                        for f, dt in fields.items()}
            else:                        # extend(): awkward array of lists of records
                counts = ak.to_numpy(ak.num(value))
                flat = {f: ak.to_numpy(ak.flatten(value[f])) for f in fields}
            return ak.zip({f: ak.unflatten(np.asarray(flat[f], dtype=dt), counts)
                           for f, dt in fields.items()})
        dtype = self.branch_types[name]
        return np.asarray(value, dtype=dtype.base).reshape((-1,) + dtype.shape)

    def extend(self, arrays):
        """Write many entries at once: {branch: array}, vectors as (N, 3) arrays and
        collections as awkward arrays of lists of records (labels already encoded)."""
        self.flush()
        self._write({k: self._array(k, arrays[k]) for k in self.branch_names})

    def flush(self):
        """Write the buffered entries."""
        if self._n_buffered == 0:
            return
        arrays = {k: self._array(k, v) for k, v in self._buffer.items()}
        self._buffer = {k: [] for k in self._buffer}
        self._n_buffered = 0
        self._write(arrays)

    def close(self):
        """Write what is left (an empty tree if nothing was filled) and close the file."""
        self.flush()
        if self.branch_names:
            self._make_tree()
        else:
            warnings.warn(f'no branches declared, {self.name!r} not written (uproot needs at least one branch)')
        self.file.close()

    def _make_tree(self):
        if self._tree is None:
            types = dict(self.branch_types)
            for name, fields in self.collections.items():
                types[name] = 'var * {' + ', '.join(f'{f}: {dt.name}' for f, dt in fields.items()) + '}'
            self._tree = self.file.mktree(self.name, types)

    def _write(self, arrays):
        self._make_tree()
        self._tree.extend(arrays)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def init_muon_branches(tree):
    """Declare the muon variable branches on ``tree`` (a TreeWriter)."""
    tree.add_branches({
        'muon_id':        np.int32,
        'charge_event':   np.int32,
        'crossed_tpc':    np.int32,    # number of the tpc crossed
        'total_length':   np.float32,  # track length in the tpc [cm]
        'dE':             np.float32,  # total track energy [MeV]
        'direction':      VEC3,
        'start_position': VEC3,
        'end_position':   VEC3,
    })


# trap_type is stored as an int: jagged string branches are not supported by uproot
TRAP_TYPES = {'ACL': 0, 'LCM': 1}

SUM_HIT_FIELDS = {
    'ADC':       np.int32,
    'trap_type': np.int32,    # TRAP_TYPES code; fill() also accepts 'ACL' / 'LCM'
    'sum':       np.float32,  # total PE of the sum hit
    'clipped':   np.bool_,    # this light trap had a clipped channel
    'trap_num':  np.int32,
    'n_hits':     np.int32,    # sum hits this trap had in the event (only the in-time one is kept)
    'dropped_pe': np.float32,  # total PE of the discarded out-of-time sum hits of this trap
}


def init_light_hits_branches(tree):
    """Declare the light variable branches on ``tree`` (a TreeWriter)."""
    tree.add_branches({
        'light_event': np.int32,
        'acl_tpc_hit': np.float32,  # total PE of the ACL sum TPC hit
        'lcm_tpc_hit': np.float32,  # total PE of the LCM sum TPC hit
        'clipped':     np.bool_,    # any clipped channel
    })
    tree.add_collection('sum_hit', SUM_HIT_FIELDS, encoders={'trap_type': TRAP_TYPES})


BRANCH_GROUPS = {
    'muon_track': init_muon_branches,
    'light_hits': init_light_hits_branches,
}


INPUT_FILES_KEY = "input_files"


def read_input_files(file_name):
    """List of input file names stored in an output file; index it with the file_index branch."""
    with uproot.open(file_name) as f:
        return str(f[INPUT_FILES_KEY]).split('\n')


def create_output_file(file_name, branch_groups, input_files=(), chunk_size=10000):
    """Create ``file_name`` with a "tpc_muon" TTree holding the requested branch groups.

    The tree always has a "file_index" branch: the position of the entry's input file
    in ``input_files``, which is stored in the file as a newline-separated TObjString
    "input_files" (read it back with read_input_files).

    Args:
        file_name: output ROOT file path (overwritten if it exists).
        branch_groups: list of group names from BRANCH_GROUPS,
                       e.g. ["muon_track", "light_hits"] or ["light_hits"].
        input_files: input file names, in the order file_index refers to.
        chunk_size: entries buffered by fill() before they are written.

    Returns a TreeWriter; use it as a context manager or call close() when done.
    """
    unknown = set(branch_groups) - set(BRANCH_GROUPS)
    if unknown:
        raise ValueError(f'unknown branch groups {sorted(unknown)}, options: {list(BRANCH_GROUPS)}')

    file = uproot.recreate(file_name)
    file[INPUT_FILES_KEY] = '\n'.join(str(name) for name in input_files)

    tree = TreeWriter(file, TREE_NAME, chunk_size)
    tree.add_branches({'file_index': np.int32})   # position of the input file in "input_files"
    for group in branch_groups:
        BRANCH_GROUPS[group](tree)
    return tree
