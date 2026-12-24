import numpy as np 
import matplotlib.pyplot as plt 
import h5py 
import glob 
from h5flow.data import dereference

from flow_utils import *
from detector_mapping import *  
from output_file import * 

def _no_selected_tracks():
    '''Empty select_muon_tracks output, for files where no track passes'''
    return np.zeros(0, dtype=int), np.zeros(0, dtype=int), np.ma.masked_all((0, 0), dtype=int)

def select_muon_tracks(input_h5_file, is_data = True, threshold_triggers=True):
    '''
    This function returns the indices of muon tracks that pass the selection criteria:
    - Be a2c 
    - Have a single TPC light hit on each of the TPCs crossed by the track (likely one if a2c only, and two if a2a)

    Returns:
        selected_track_idx: 1D array with the indices of the selected tracks
                            in analysis/rock_muon_tracks/data
        selected_light_idx: 1D array with the index of the light event in
                            light/events/data of each selected track
        selected_sum_tpc_hit_idx: masked array of shape (n_selected, max_n_hits) with the
                                  indices in light/sum_tpc_hits/data of all the TPC light
                                  hits of each selected track's light event
                                  (masked entries are padding)
    ''' 
    tracks = input_h5_file['analysis/rock_muon_tracks/data']
    tracks_total_idx = np.arange(len(tracks))
    tracks_a2c_check = [np.any(itrack['a2c']) for itrack in tracks]
    tracks_a2c_idx = tracks_total_idx[np.asarray(tracks_a2c_check, dtype=bool)]
    if len(tracks_a2c_idx) == 0:
        return _no_selected_tracks()

    # Well defined, every track should have a charge event! 
    charge_idx = tracks_to_charge(input_h5_file, tracks_a2c_idx)
    light_idx = charge_to_light(input_h5_file,charge_idx[:,0])[:,0]

    # Data only: keep either threshold (trig_type == 0) or beam (trig_type == 1) triggers.
    # MC files have no trig_type. Rejected tracks are masked, like the ones with no light event
    if is_data:
        trig_type = input_h5_file['light/events/data']['trig_type']
        wanted_trig = 0 if threshold_triggers else 1
        keep = ~np.ma.getmaskarray(light_idx)
        keep[keep] = trig_type[light_idx.data[keep]] == wanted_trig
        light_idx = np.ma.masked_where(~keep, light_idx)


    valid_light_idx = ~np.ma.getmaskarray(light_idx)
    if not np.any(valid_light_idx):   # no a2c track has a light event
        return _no_selected_tracks()
    sum_tpc_hit_idx_valid = light_to_tpc_hits(input_h5_file, light_idx.data[valid_light_idx])

    sum_tpc_hit_idx = np.ma.masked_all((len(light_idx),sum_tpc_hit_idx_valid.shape[1]),
                                   dtype=sum_tpc_hit_idx_valid.dtype)

    sum_tpc_hit_idx[valid_light_idx] = sum_tpc_hit_idx_valid
    track_light_hit_assn = [np.any(itrack) for itrack in ~sum_tpc_hit_idx.mask]
    tracks_a2c_w_light_hit_idx = tracks_a2c_idx[track_light_hit_assn]
    if len(tracks_a2c_w_light_hit_idx) == 0:   # no a2c track has a TPC light hit
        return _no_selected_tracks()
    
    # For each a2c track flatten the a2c to quickly check which tpcs were crossed.
    # a2c is [module, side] with side 0 = low-x anode, but the light tpc index is
    # 2*module + (1 - side) (even light tpc = high-x half), so reverse the side axis first
    crossed_tpc_check = [itrack['a2c'][:, ::-1].flatten() for itrack in tracks[tracks_a2c_w_light_hit_idx]]

    # TPC and light trap of every light hit, for the tracks with at least one hit
    hit_idx = sum_tpc_hit_idx[track_light_hit_assn]
    hit_mask = np.ma.getmaskarray(hit_idx)
    all_hits = input_h5_file['light/sum_tpc_hits/data']
    all_hit_tpc = all_hits['tpc']          # one uint8 column, small
    all_hit_trap = all_hits['trap_type']   # one uint8 column, small
    hit_tpc = all_hit_tpc[hit_idx.filled(0)]
    hit_trap = all_hit_trap[hit_idx.filled(0)]

    # Count the hits per track in each of the 8 TPCs and 2 light traps
    n_trk = len(hit_idx)
    n_hits_per_tpc_trap = np.zeros((n_trk, 8, 2), dtype=int)
    rows = np.broadcast_to(np.arange(n_trk)[:, None], hit_idx.shape)
    np.add.at(n_hits_per_tpc_trap,
              (rows[~hit_mask], hit_tpc[~hit_mask], hit_trap[~hit_mask]),
              1)

    crossed_tpc = np.array(crossed_tpc_check, dtype=bool).reshape(-1, 8)    # (n_trk, 8)

    # Exactly one hit in each light trap on every TPC the track crosses

    # Note thas this condition requires exactly one TPC hit on both LCM and ACL
    # Should I consider extending this to at least one on each light trap? 
    # Naively I would always expect a light hit on both. 

    one_per_trap = np.all(n_hits_per_tpc_trap == 1, axis=2)   # (n_trk, 8)
    light_tpc_match = np.all(one_per_trap | ~crossed_tpc, axis=1)

    # My comment: by this point I already know what tpcs are crossed
    # and if those tpcs have the requirement of one sum tpc hit per light trap

    selected_track_idx = tracks_a2c_w_light_hit_idx[light_tpc_match]
    selected_light_idx = light_idx[track_light_hit_assn][light_tpc_match].data
    selected_sum_tpc_hit_idx = hit_idx[light_tpc_match]

    return selected_track_idx, selected_light_idx, selected_sum_tpc_hit_idx

def keep_in_time_sum_hits(det_hits):
    '''
    Keep one sum hit per detector (light trap): when a trap has more than one,
    keep the one closest in time to the other traps of the tpc

    The reference time is the median sample_idx of all the sum hits of the tpc
    (the prompt light; out-of-time hits are a small minority). Ties go to the larger sum

    args:
        det_hits: light/sum_hits rows of one tpc in one light event

    Returns:
        kept: one row per detector, sorted by det
        n_hits: number of sum hits each kept detector had
        dropped_pe: total PE of the discarded hits of each kept detector
    '''
    if len(det_hits) == 0:
        return det_hits, np.zeros(0, dtype=int), np.zeros(0)

    ref = np.median(det_hits['sample_idx'])
    dt = np.abs(det_hits['sample_idx'].astype(float) - ref)
    # per det: closest in time first, then larger sum
    order = np.lexsort((-det_hits['sum'], dt, det_hits['det']))
    sorted_hits = det_hits[order]
    _, first, n_hits = np.unique(sorted_hits['det'], return_index=True, return_counts=True)
    kept = sorted_hits[first]

    total_pe = np.add.reduceat(sorted_hits['sum'].astype(float), first)
    dropped_pe = total_pe - kept['sum']

    return kept, n_hits, dropped_pe


def get_data_products(f, tree, branches, sel_track_idx, sel_light_idx, file_index=0):
    '''
    Fill the output TTree with one entry per (selected track, crossed TPC)

    Args: 
        f: input h5 file
        tree: TreeWriter from output_file.create_output_file, made with the same branches
        branches: branch groups to fill, e.g. ["muon_track"] or ["muon_track", "light_hits"]
        sel_track_idx: selected track indices in analysis/rock_muon_tracks/data (from select_muon_tracks)
        sel_light_idx: light event index in light/events/data of each selected track (from select_muon_tracks)
        file_index: index of the input file, stored in the file_index branch
    '''
    fill_muon = 'muon_track' in branches
    fill_light = 'light_hits' in branches

    selected_tracks = f['analysis/rock_muon_tracks/data'][sel_track_idx]

    # Readout channels of each light tpc, and the detector (trap) each channel belongs to
    tpc_channels = [tpc_to_light_channels(itpc) for itpc in range(0, 8)]
    channel_dets = [channels_to_light_traps(adcs, chans)[1:] for adcs, chans in tpc_channels]   # (dets, trap_types)

    # Iterate over each track and retrieve the products of interest
    for this_track_idx, this_track_light_idx, itrack in zip(sel_track_idx, sel_light_idx, selected_tracks):
        # Collapse the array in the way used by the light tpc hits 
        a2c_tpcs = itrack['a2c'][:, ::-1].flatten()

        if fill_muon:
            # dereference needs the row index in analysis/rock_muon_tracks/data, not rock_muon_id
            this_track_segs = drop_padding(tracks_to_segs(f, [this_track_idx], indices_only=False)[0], 'rock_segment_id')
            direction = np.array([itrack['PCA_i'], itrack['PCA_j'], itrack['PCA_k']])
            # Orientation used to order the segment points: from the track start to its end
            track_axis = np.array([itrack['x_end'] - itrack['x_start'],
                                   itrack['y_end'] - itrack['y_start'],
                                   itrack['z_end'] - itrack['z_start']])

        if fill_light:
            # One wvfm row per light event: samples is (n_adc=8, n_channel=64, n_sample=1000)
            this_track_wvfms = light_to_wvfms(f, [this_track_light_idx], indices_only=False)[0, 0]['samples']
            # Per-detector light hits of the light event (fields: tpc, det, sum, ...), padding removed
            this_track_sum_hits = drop_padding(light_to_sum_hits(f, [this_track_light_idx], indices_only=False)[0])
            # Per-TPC, per-trap light hits of the light event (fields: tpc, trap_type, sum, ...), padding removed
            this_track_sum_tpc_hits = drop_padding(light_to_tpc_hits(f, [this_track_light_idx], indices_only=False)[0])

        for itpc in np.flatnonzero(a2c_tpcs):
            entry = {'file_index': file_index}

            if fill_muon:
                this_tpc_segs = this_track_segs[this_track_segs['io_group'] == itpc + 1]
                # Start/end of the track portion in this tpc: the segment points that are
                # first and last along the track
                points = np.concatenate([
                    np.column_stack([this_tpc_segs['x_start'], this_tpc_segs['y_start'], this_tpc_segs['z_start']]),
                    np.column_stack([this_tpc_segs['x_end'], this_tpc_segs['y_end'], this_tpc_segs['z_end']])])
                proj = points @ track_axis

                entry.update(
                    muon_id=itrack['rock_muon_id'],
                    charge_event=itrack['event_id'],
                    crossed_tpc=itpc,
                    total_length=np.sum(this_tpc_segs['dx']),   # cm
                    dE=np.sum(this_tpc_segs['dE']),             # MeV
                    direction=direction,
                    start_position=points[np.argmin(proj)],
                    end_position=points[np.argmax(proj)],
                )

            if fill_light:
                # Clipped channels of this tpc
                adcs, chans = tpc_channels[itpc]
                dets, traps = channel_dets[itpc]
                clipped_channels_bool = check_clipped(this_track_wvfms[adcs, chans])   # one per active channel

                # TPC hits: the selection requires exactly one per light trap in a crossed tpc
                tpc_hits = this_track_sum_tpc_hits[this_track_sum_tpc_hits['tpc'] == itpc]
                acl_pe = np.sum(tpc_hits['sum'][tpc_hits['trap_type'] == 0])
                lcm_pe = np.sum(tpc_hits['sum'][tpc_hits['trap_type'] == 1])

                # Sum hits of the detectors (light traps) of this tpc, one per detector:
                # the one in time with the other traps
                det_hits, n_hits, dropped_pe = keep_in_time_sum_hits(
                    this_track_sum_hits[this_track_sum_hits['tpc'] == itpc])
                sum_hits = []
                for hit, n, pe_out in zip(det_hits, n_hits, dropped_pe):
                    in_det = dets == hit['det']
                    sum_hits.append(dict(
                        ADC=adcs[in_det][0],
                        trap_type=traps[in_det][0],   # 0 = ACL, 1 = LCM
                        sum=hit['sum'],
                        clipped=np.any(clipped_channels_bool[in_det]),
                        trap_num=hit['det'],
                        n_hits=n,
                        dropped_pe=pe_out,
                    ))

                entry.update(
                    light_event=this_track_light_idx,
                    acl_tpc_hit=acl_pe,
                    lcm_tpc_hit=lcm_pe,
                    clipped=np.any(clipped_channels_bool),
                    sum_hit=sum_hits,
                )

            tree.fill(entry)