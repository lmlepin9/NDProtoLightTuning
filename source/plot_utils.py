import os

import matplotlib.pyplot as plt
import numpy as np
from stats_utils import poisson_errors, data_mc_chi2, median_ratio



def chi2_label(x_data, x_mc, bins, mc_norm=1.0):

    ''' Reduced chi2 as text for the legend, same arguments as data_mc_chi2 '''

    chi2_value, ndf = data_mc_chi2(x_data, x_mc, bins, mc_norm=mc_norm)

    return rf"$\chi^2$/ndof = {chi2_value:.1f}/{ndf} = {chi2_value / ndf:.2f}"


def plot_ratio_per_tpc(ratio_per_tpc, trap_type, out_dir="../output"):

    '''
     Ratio of the data and MC median light as a function of the TPC
     The error bars are statistical only

     Args:
        ratio_per_tpc: dictionary {tpc: (ratio, error)} returned by plot_light_per_tpc
        trap_type: light trap type, "ACL" or "LCM", used in the title and file name
        out_dir: directory where the figure is saved
    '''

    tpcs = np.array(sorted(ratio_per_tpc))
    ratios, errors = np.array([ratio_per_tpc[itpc] for itpc in tpcs]).T

    fig, ax = plt.subplots()
    ax.axhline(1, color="gray", linestyle="--", linewidth=1, label="data = MC")
    ax.errorbar(tpcs, ratios, yerr=errors, fmt="o", color="black", label="median data/MC")
    for itpc, ratio, error in zip(tpcs, ratios, errors):
        ax.annotate(f"{ratio:.2f}", (itpc, ratio + error), xytext=(0, 5),
                    textcoords="offset points", ha="center")

    ax.set_xticks(tpcs)
    ax.set_ylim(0, 1.4 * max((ratios + errors).max(), 1))
    ax.set_xlabel("TPC")
    ax.set_ylabel("Median light, data / MC")
    ax.set_title(f"{trap_type} light, data vs MC",size=20)
    ax.legend()
    fig.savefig(os.path.join(out_dir, f"median_ratio_per_tpc_{trap_type.lower()}.png"), dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)



def plot_light_per_tpc(data, mc, column="acl_tpc_hit", n_bins=20, mc_scale=1.0, mc_norm=1.0, out_dir="../output"):

    '''
     This function makes one data/MC plot of the summed light per TPC
     and saves each of them as a png in out_dir

     The binning is chosen per TPC: n_bins uniform bins from 0 up to the
     95th percentile of data or MC, whichever is larger. This way the long
     tail does not squeeze the bulk of the distributions into a few bins.
     Histograms show the number of tracks per bin, with the MC multiplied by mc_norm. The
     fraction of events beyond the plotted range is printed.

     Args:
        data, mc: selections returned by read_muon_selection
        column: variable to plot, "acl_tpc_hit" or "lcm_tpc_hit"
        n_bins: number of bins
        mc_scale: factor applied to the MC light
        mc_norm: factor applied to the MC counts
        out_dir: directory where figures are saved

     Returns:
        chi2_per_tpc: dictionary {tpc: (chi2, ndf)}, same values as in the legends
        ratio_per_tpc: dictionary {tpc: (median data/MC ratio, error)}, same values as in the legends
    '''

    os.makedirs(out_dir, exist_ok=True)
    detector = column.split("_")[0].upper()
    mc_label = "MC" if mc_scale == 1.0 else f"MC x {mc_scale:g}"
    chi2_per_tpc = {}
    ratio_per_tpc = {}

    for itpc in np.union1d(data["crossed_tpc"].to_numpy(), mc["crossed_tpc"].to_numpy()):
        x_data = data[data["crossed_tpc"] == itpc][column].to_numpy()
        x_mc = mc[mc["crossed_tpc"] == itpc][column].to_numpy() * mc_scale
        if len(x_data) == 0 or len(x_mc) == 0:
            print(f"TPC {itpc}: no events in data or MC, skipping")
            continue

        # Round the upper edge up to a multiple of 50 PE
        upper = max(np.percentile(x_data, 95), np.percentile(x_mc, 95))
        upper = 50 * np.ceil(upper / 50)
        binning = np.linspace(0, upper, n_bins + 1)

        fig, ax, ax_ratio = plot_data_mc(x_data, x_mc, binning, xlabel="sum TPC hits [PE]",
                                         data_label=f'data ({len(x_data)} tracks)',
                                         mc_label=f'{mc_label} ({len(x_mc)} tracks x {mc_norm:.2f})',
                                         mc_norm=mc_norm, show_median_ratio=True)
        ax.set_title(f"{detector}, TPC {itpc}",size=20)
        chi2_per_tpc[int(itpc)] = data_mc_chi2(x_data, x_mc, binning, mc_norm=mc_norm)
        ratio_per_tpc[int(itpc)] = median_ratio(x_data, x_mc)
        fig.savefig(os.path.join(out_dir, f"{column}_tpc{itpc}.png"), dpi=150, bbox_inches="tight")
        plt.show()
        plt.close(fig)

        print(f"TPC {itpc}: range 0-{upper:.0f} PE, beyond range: "
              f"data {np.mean(x_data > upper):.1%}, MC {np.mean(x_mc > upper):.1%}")

    return chi2_per_tpc, ratio_per_tpc


def plot_data_mc(x_data, x_mc, bins, xlabel="", data_label="data", mc_label="MC",
                 mc_norm=1.0, ratio_max=3, show_median_ratio=False):

    '''
     Data (points) and MC (line) histograms, with the data/MC ratio in a bottom panel

     In the ratio panel the error bars are the data Poisson errors and the gray band is the
     MC statistical uncertainty. Bins without MC have no ratio and are not drawn. Ratios
     above ratio_max are shown as triangles at the top edge of the panel

     Args:
        x_data, x_mc: values to histogram
        bins: bin edges
        xlabel: label of the x axis
        data_label, mc_label: legend labels
        mc_norm: factor applied to the MC counts
        ratio_max: upper limit of the ratio axis
        show_median_ratio: add the ratio of the data and MC medians of x to the legend

     Returns:
        fig, ax, ax_ratio: figure, main panel and ratio panel
    '''

    fig, (ax, ax_ratio) = plt.subplots(2, 1, sharex=True, figsize=(6.4, 6),
                                       gridspec_kw={"height_ratios": [3, 1], "hspace": 0.06})

    # Main panel
    plot_data_points(ax, x_data, bins, label=data_label)
    ax.hist(np.asarray(x_mc), bins=bins, weights=np.full(len(x_mc), mc_norm),
            histtype="step", label=mc_label,color='red')
    legend_title = chi2_label(x_data, x_mc, bins, mc_norm=mc_norm)
    if show_median_ratio:
        ratio_of_medians, error = median_ratio(x_data, x_mc)
        legend_title += f"\nmedian data/MC = {ratio_of_medians:.2f} $\\pm$ {error:.2f}"
    ax.legend(title=legend_title)
    ax.set_ylabel("Tracks / bin")

    # Ratio panel
    h_data, edges = np.histogram(np.asarray(x_data), bins=bins)
    h_mc, _ = np.histogram(np.asarray(x_mc), bins=bins)
    err_low, err_high = poisson_errors(h_data)
    centers = 0.5 * (edges[:-1] + edges[1:])

    has_mc = h_mc > 0
    mc_rel_err = 1 / np.sqrt(np.where(has_mc, h_mc, np.nan))   # from the counts before scaling
    mc_or_nan = np.where(has_mc, h_mc * mc_norm, np.nan)
    ratio = h_data / mc_or_nan

    ax_ratio.bar(centers, 2 * mc_rel_err, bottom=1 - mc_rel_err, width=np.diff(edges),
                 color="gray", alpha=0.3, linewidth=0)
    ax_ratio.axhline(1, color="gray", linestyle="--", linewidth=1)

    inside = has_mc & (ratio <= ratio_max)
    ax_ratio.errorbar(centers[inside], ratio[inside],
                      yerr=[(err_low / mc_or_nan)[inside], (err_high / mc_or_nan)[inside]],
                      fmt="o", markersize=4, linewidth=1.2, color="black")
    above = has_mc & (ratio > ratio_max)
    ax_ratio.plot(centers[above], np.full(above.sum(), 0.95 * ratio_max), "^",
                  markersize=5, color="black")

    ax_ratio.set_ylim(0, ratio_max)
    ax_ratio.set_ylabel("data / MC")
    ax_ratio.set_xlabel(xlabel)
    fig.align_ylabels()

    return fig, ax, ax_ratio


def plot_data_points(ax, x, bins, label="data", color="black"):

    '''
     Plot the histogram of x as points at the bin centers with Poisson errors
     Empty bins are not drawn

     Args:
        ax: matplotlib axes
        x: values to histogram
        bins: bin edges
        label: legend label
        color: color of the points
    '''

    counts, edges = np.histogram(np.asarray(x), bins=bins)
    err_low, err_high = poisson_errors(counts)
    centers = 0.5 * (edges[:-1] + edges[1:])

    filled = counts > 0
    ax.errorbar(centers[filled], counts[filled],
                yerr=[err_low[filled], err_high[filled]],
                fmt="o", markersize=4, linewidth=1.2, color=color, label=label, zorder=3)