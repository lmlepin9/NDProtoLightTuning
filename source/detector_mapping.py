import os
import numpy as np 
import matplotlib.pyplot as plt 
import h5py 
import glob 
from h5flow.data import dereference
import yaml

FLOW_CLIP_THRESHOLD = 32764   # ADC counts, as in ndlar_flow develop

def check_clipped(wvfms, threshold=FLOW_CLIP_THRESHOLD):
    '''
    This function checks which waveforms are clipped (ADC saturated),
    reproducing exactly the 'clipped' flag of ndlar_flow (develop,
    reco/light/adc64_event_generator.py):

        clipped = np.any(np.abs(voltage) >= 32764, axis=-1)

    evaluated on the raw int16 ADC counts. Being identical to flow means
    inheriting its int16 behaviour: np.abs(-32768) overflows to -32768,
    so samples == -32768 are NOT flagged, while -32764..-32767 are

    Use the RAW waveforms (light/wvfm/data['samples'], int16 ADC counts,
    a direct copy of flow's 'voltage'), not cwvfm

    args:
        wvfms: array of shape (..., n_samples), e.g. (n_adc, n_chan, 1000)
               or (n_chan, 1000). Plain or masked array
        threshold: saturation threshold in ADC counts (flow: 32764)

    Returns:
        clipped: boolean array of shape wvfms.shape[:-1], True if the
                 waveform is clipped (masked/padded waveforms are False,
                 like flow's zero-filled invalid channels)
    '''
    # Masked entries -> 0, and keep int16 so np.abs behaves as in flow
    w = np.ma.filled(np.ma.asarray(wvfms), 0).astype(np.int16)

    return np.any(np.abs(w) >= threshold, axis=-1)

# Copied from ndlar_flow/data/proto_nd_flow; resolved relative to this file, not the cwd
LIGHT_GEO_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'light_module_desc-5.0.1.yaml')

def tpc_to_light_channels(tpc, geo_file=LIGHT_GEO_FILE):
    '''
    This function returns the light readout channels of a given light TPC,
    using the det_adc and det_chan maps of the light geometry file
    (the same file ndlar_flow uses for data, GeometryData.yaml)

    args:
        tpc: light tpc index (0-7), same numbering as light/sum_tpc_hits (= io_group - 1)
        geo_file: light geometry yaml

    Returns:
        adcs: 1D array with the adc index of each channel of the tpc
        chans: 1D array with the channel index within its adc
               (index light/wvfm/data['samples'] as samples[adcs, chans])
    '''
    with open(geo_file) as fh:
        geo = yaml.safe_load(fh)

    adcs, chans = [], []
    for det, adc in geo['det_adc'][tpc].items():
        for ch in geo['det_chan'][tpc][det]:
            adcs.append(adc)
            chans.append(ch)

    # unique (adc, chan) pairs, sorted by adc then channel
    pairs = np.unique(np.array([adcs, chans]).T, axis=0)

    return pairs[:, 0], pairs[:, 1]


TRAP_NAMES = {0: 'ACL', 1: 'LCM'}   # trap_type convention of light/sum_tpc_hits

def channels_to_light_traps(adcs, chans, geo_file=LIGHT_GEO_FILE):
    '''
    This function returns the light trap (detector) each readout channel belongs to,
    using the det_adc, det_chan and det_geom maps of the light geometry file.
    Same convention as ndlar_flow (reco/light/wvfm_sum.py): trap_type = det_geom[tpc][det],
    so trap_type matches light/sum_tpc_hits['trap_type'] and det matches light/sum_hits['det']

    A channel number alone is ambiguous (each adc has its own 0-63), so give the
    (adc, chan) pairs, e.g. the output of tpc_to_light_channels

    args:
        adcs: adc index of each channel (scalar or array, broadcast against chans)
        chans: channel index within its adc
        geo_file: light geometry yaml

    Returns (same shape as the broadcast inputs, -1 for channels not in the map):
        tpcs: light tpc index (0-7) of each channel
        dets: detector index within the tpc (0-15)
        trap_types: 0 = ACL, 1 = LCM (see TRAP_NAMES)
    '''
    with open(geo_file) as fh:
        geo = yaml.safe_load(fh)

    # (adc, chan) -> (tpc, det, trap_type); every mapped pair is unique in the yaml
    lut = {}
    for tpc in geo['det_adc']:
        for det, adc in geo['det_adc'][tpc].items():
            for ch in geo['det_chan'][tpc][det]:
                lut[(adc, ch)] = (tpc, det, geo['det_geom'][tpc][det])

    adcs, chans = np.broadcast_arrays(np.atleast_1d(adcs), np.atleast_1d(chans))
    out = np.array([lut.get((int(a), int(c)), (-1, -1, -1))
                    for a, c in zip(adcs.ravel(), chans.ravel())],
                   dtype=int).reshape(adcs.shape + (3,))

    return out[..., 0], out[..., 1], out[..., 2]