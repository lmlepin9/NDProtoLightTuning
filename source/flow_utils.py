import numpy as np 
import matplotlib.pyplot as plt 
import h5py 
import glob 
from h5flow.data import dereference
import yaml


def tracks_to_segs(h5_file, list_of_track_index, indices_only=True):
    ''' 
    This function returns the segments linked to the input tracks
    (their indices or the rows themselves)

    args: 
        h5_file: input flow file
        list_of_track_index: list of the input tracks
        indices_only: if True (default) return indices, if False return the
                      segment rows from analysis/rock_muon_segments/data
    
    Returns:
        seg: masked array of shape (n_tracks, max_n_segments) with either the
             indices of the segments in analysis/rock_muon_segments/data
             (indices_only=True) or the segment rows themselves, with all their
             fields (indices_only=False). Masked entries are padding
    '''

    track_seg_ref = h5_file['analysis/rock_muon_tracks/ref/analysis/rock_muon_segments/ref']
    muon_segments = h5_file['analysis/rock_muon_segments/data']
    track_seg_region = h5_file['analysis/rock_muon_tracks/ref/analysis/rock_muon_segments/ref_region']

    seg = dereference(list_of_track_index,
                      track_seg_ref,
                      muon_segments,
                      track_seg_region,
                      indices_only=indices_only)

    return seg

def tracks_to_charge(h5_file, list_of_track_index, indices_only=True):
    ''' 
    This function returns the charge events linked to the input tracks
    (their indices or the rows themselves)

    args: 
        h5_file: input flow file
        list_of_track_index: list of the input tracks
        indices_only: if True (default) return indices, if False return the
                      charge event rows from charge/events/data
    
    Returns:
        charge: masked array of shape (n_tracks, max_n_charge_events) with either the
                indices of the charge events in charge/events/data
                (indices_only=True) or the charge event rows themselves, with all
                their fields (indices_only=False). Masked entries are padding
    '''

    track_charge_ref = h5_file['charge/events/ref/analysis/rock_muon_tracks/ref']
    charge_events = h5_file['charge/events/data']
    track_charge_region = h5_file['analysis/rock_muon_tracks/ref/charge/events/ref_region']

    charge = dereference(list_of_track_index,
                         track_charge_ref,
                         charge_events,
                         track_charge_region,
                         indices_only=indices_only,
                         ref_direction=(1,0))

    return charge

def charge_to_light(h5_file, list_of_charge_index, indices_only=True):
    ''' 
    This function returns the light events linked to the input charge events
    (their indices or the rows themselves)

    args: 
        h5_file: input flow file
        list_of_charge_index: list of the input charge events
        indices_only: if True (default) return indices, if False return the
                      light event rows from light/events/data
    
    Returns:
        light: masked array of shape (n_charge_events, max_n_light_events) with either the
               indices of the light events in light/events/data
               (indices_only=True) or the light event rows themselves, with all
               their fields (indices_only=False). Masked entries are padding
    '''

    charge_light_ref = h5_file['charge/events/ref/light/events/ref']
    light_events = h5_file['light/events/data']
    charge_light_region = h5_file['charge/events/ref/light/events/ref_region']

    light = dereference(list_of_charge_index,
                        charge_light_ref,
                        light_events,
                        charge_light_region,
                        indices_only=indices_only)

    return light

def light_to_wvfms(h5_file, list_of_light_index, indices_only=True): 
    ''' 
    This function returns the waveforms linked to the input light events
    (their indices or the rows themselves)

    args: 
        h5_file: input flow file
        list_of_light_index: list of the input light events
        indices_only: if True (default) return indices, if False return the
                      waveform rows from light/wvfm/data
    
    Returns:
        wvfm: masked array of shape (n_light_events, max_n_wvfms) with either the
              indices of the waveforms in light/wvfm/data
              (indices_only=True) or the waveform rows themselves, with all
              their fields, e.g. 'samples' (indices_only=False). Masked entries are padding
    '''

    light_waveforms_ref = h5_file['light/events/ref/light/wvfm/ref']
    light_waveforms = h5_file['light/wvfm/data']
    light_waveforms_region = h5_file['light/events/ref/light/wvfm/ref_region']

    wvfm = dereference(list_of_light_index,
                       light_waveforms_ref,
                       light_waveforms,
                       light_waveforms_region,
                       indices_only=indices_only)

    return wvfm

def light_to_tpc_hits(h5_file, list_of_light_index, indices_only=True):
    '''
    This function returns the light tpc hits linked to the input light events
    (their indices or the rows themselves)

    args: 
        h5_file: input flow file
        list_of_light_index: list of the input light events
        indices_only: if True (default) return indices, if False return the
                      TPC light hit rows from light/sum_tpc_hits/data
    
    Returns:
        tpc_hit: masked array of shape (n_light_events, max_n_tpc_hits) with either the
                 indices of the TPC light hits in light/sum_tpc_hits/data
                 (indices_only=True) or the hit rows themselves, with all their
                 fields, e.g. tpc, trap_type (indices_only=False). Masked entries are padding
    '''

    light_tpc_hits_ref = h5_file['light/events/ref/light/sum_tpc_hits/ref']
    light_tpc_hits = h5_file['light/sum_tpc_hits/data']
    light_tpc_hits_region = h5_file['light/events/ref/light/sum_tpc_hits/ref_region']

    tpc_hit = dereference(list_of_light_index,
                          light_tpc_hits_ref,
                          light_tpc_hits,
                          light_tpc_hits_region,
                          indices_only=indices_only)

    return tpc_hit

def light_to_sum_hits(h5_file, list_of_light_index, indices_only=True):
    '''
    This function returns the per-detector light hits linked to the input light events
    (their indices or the rows themselves)

    args: 
        h5_file: input flow file
        list_of_light_index: list of the input light events
        indices_only: if True (default) return indices, if False return the
                      detector light hit rows from light/sum_hits/data
    
    Returns:
        sum_hit: masked array of shape (n_light_events, max_n_sum_hits) with either the
                 indices of the detector light hits in light/sum_hits/data
                 (indices_only=True) or the hit rows themselves, with all their
                 fields, e.g. tpc, det (indices_only=False). Masked entries are padding
    '''

    light_sum_hits_ref = h5_file['light/events/ref/light/sum_hits/ref']
    light_sum_hits = h5_file['light/sum_hits/data']
    light_sum_hits_region = h5_file['light/events/ref/light/sum_hits/ref_region']

    sum_hit = dereference(list_of_light_index,
                          light_sum_hits_ref,
                          light_sum_hits,
                          light_sum_hits_region,
                          indices_only=indices_only)

    return sum_hit

def drop_padding(rows, field='id'):
    '''
    This function removes the masked (padding) entries of a 1D structured
    masked array, e.g. one row of the output of the functions above with
    indices_only=False

    args:
        rows: 1D structured masked array
        field: field used to find the padding (any field works, the whole
               entry is masked): 'id' for hits, 'rock_segment_id' for segments

    Returns:
        plain structured array with only the real entries
    '''
    return rows[~np.ma.getmaskarray(rows[field])].data