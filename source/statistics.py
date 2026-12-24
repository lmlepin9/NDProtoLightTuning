import numpy as np
from scipy.special import xlogy
from scipy.stats import chi2 as chi2_dist


def _prepare_histograms(data_counts, mc_counts, mc_norm):
    '''
    Check the two histograms, remove the bins that are empty in both and get the MC normalization

    Returns:
        data, mc: counts of the bins that are not empty in both histograms
        mc_norm: factor that scales the MC to the data
        ndf: number of degrees of freedom
    '''
    data = np.asarray(data_counts, dtype=float)
    mc = np.asarray(mc_counts, dtype=float)

    if data.ndim != 1 or data.shape != mc.shape:
        raise ValueError(f"Expected two 1D histograms with the same bins, got {data.shape} and {mc.shape}")
    for name, counts in (("data", data), ("mc", mc)):
        if np.any(counts < 0) or np.any(counts != np.round(counts)):
            raise ValueError(f"{name} must have raw counts per bin (no density=True, no weights)")
        if counts.sum() == 0:
            raise ValueError(f"{name} histogram is empty")

    filled = (data + mc) > 0
    data, mc = data[filled], mc[filled]

    if mc_norm is None:
        # Shape comparison: one degree of freedom is used by the normalization
        return data, mc, data.sum() / mc.sum(), len(data) - 1
    if not mc_norm > 0:
        raise ValueError(f"mc_norm must be positive, got {mc_norm}")
    return data, mc, mc_norm, len(data)


def chi2_test(data_counts, mc_counts, mc_norm=None, mc_stat=True):
    '''
    Chi-2 between a data and a MC histogram, with s = mc_norm:
        mc_stat = True:  sum (data - s*mc)^2 / (s*(data + mc))
        mc_stat = False: sum (data - s*mc)^2 / (s*mc)   (Pearson)

    s*(data + mc) is the variance of data - s*mc when both histograms come from the
    same distribution. The p-value is approximate when many bins have few counts (below ~5):
    merge bins in that case

    Args:
        data_counts, mc_counts: raw counts per bin, from np.histogram with the same bins
        mc_norm: factor applied to the MC counts. None (default) scales the MC to the
                 number of data entries, to compare only the shapes
        mc_stat: include the statistical uncertainty of the MC. If False, the statistic is
                 infinite when a bin has data but no MC

    Returns:
        chi2: value of the statistic
        ndf: bins not empty in both histograms, minus one if mc_norm is None.
             Subtract also the number of parameters tuned with these histograms
        p_value: probability of a larger chi2 if data and MC agree
    '''
    data, mc, norm, ndf = _prepare_histograms(data_counts, mc_counts, mc_norm)

    variance = norm * (data + mc) if mc_stat else norm * mc
    with np.errstate(divide='ignore'):
        chi2 = np.sum((data - norm * mc)**2 / variance)

    return chi2, ndf, chi2_dist.sf(chi2, ndf)


def poisson_likelihood_ratio(data_counts, mc_counts, mc_norm=None, mc_stat=True):
    '''
    Poisson likelihood ratio, -2 ln(lambda), between a data and a MC histogram, with s = mc_norm:
        mc_stat = True:  2 * sum [data*ln(data/(s*mu)) + mc*ln(mc/mu)],  mu = (data + mc)/(1 + s)
        mc_stat = False: 2 * sum [s*mc - data + data*ln(data/(s*mc))]    (Baker-Cousins)

    With mc_stat = True data and MC are both Poisson counts, and mu is the best estimate of
    the expected MC counts in the bin. It becomes Baker-Cousins for a very large MC sample.
    Bins with zero counts are allowed, but when many bins have few counts (below ~5) the
    p-value comes out too small: merge bins in that case

    Args and Returns: same as chi2_test, the statistic also follows a chi-2 distribution
    '''
    data, mc, norm, ndf = _prepare_histograms(data_counts, mc_counts, mc_norm)

    # xlogy(x, y) = x*ln(y), and 0 when x = 0
    if mc_stat:
        mu = (data + mc) / (1 + norm)
        terms = xlogy(data, data / (norm * mu)) + xlogy(mc, mc / mu)
    else:
        with np.errstate(divide='ignore'):
            ratio = np.divide(data, norm * mc, out=np.zeros_like(data), where=data > 0)
        terms = norm * mc - data + xlogy(data, ratio)
    llr = 2 * np.sum(terms)

    return llr, ndf, chi2_dist.sf(llr, ndf)
