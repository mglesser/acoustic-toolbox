"""This module includes functions to compute roughness according to Daniel and Weber paper.

Functions:
    roughness_dw_freq: Computes the roughness according to Daniel and Weber method from a fine band spectrum

"""

# Standard imports
import numpy as np

# Local imports
from acoustic_toolbox.standards.iso_tr_25417_2007 import sound_pressure_level
from acoustic_toolbox.sound_quality.utilities import LTQ, bark2freq, freq2bark, db2amp
# from mosqito.sq_metrics.roughness.roughness_dw._ear_filter_coeff import (
#     _ear_filter_coeff,
# )


def roughness_dw_freq(spectrum: np.ndarray, freqs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes the roughness according to Daniel and Weber method from
    a fine band spectrum

    This function computes the global and specific roughness values
    of a signal sampled at 48 kHz.

    Parameters:
        spectrum : Input amplitude or complex frequency spectrum, dim (nperseg x nseg)
        freqs : Input frequency axis , dim (nperseg) if identical for all the blocks,
            else (nperseg x nseg).

    Returns:
        R : Roughness value in [asper], dim (nseg).
        R_spec : Specific roughness over bark axis, dim (47 bark x nseg).
        bark_axis : Frequency axis in [bark], dim (nseg).

    Warning:
        The input spectrum must be an amplitude spectrum (use abs() on complex spectrum).

    See Also:
        .roughness_dw : roughness computation from a time signal

    Notes:
        The model consists of a parallel processing structure made up
        of successive stages to calculate intermediate specific roughnesses $R'$,
        which are summed up to determine the total roughness $R$:
        $$
        R=0.25\\sum_{i=1}^{47}R'_{i}
        $$

    References:
        P. Daniel and R. Weber, “Psychoacoustical Roughness: Implementation of an Optimized Model,” 
        Acta Acustica united with Acustica, vol. 83, pp. 113–123, 1997, [[Online]](https://dael.euracoustics.org/bin/EAA/aaua_dl?document_id=62139). 

    Examples:
        >>> from acoustic_toolbox.sound_quality import roughness_dw_freq
        >>> from mosqito.sound_level_meter import comp_spectrum
        >>> import matplotlib.pyplot as plt
        >>> fc=1000
        >>> fmod=70
        >>> fs=44100
        >>> d=0.2
        >>> dB=60
        >>> time = np.arange(0, d, 1/fs)
        >>> stimulus = (0.5 * (1 + np.sin(2 * np.pi * fmod * time)) * np.sin(2 * np.pi * fc * time))
        >>> rms = np.sqrt(np.mean(np.power(stimulus, 2)))
        >>> ampl = 0.00002 * np.power(10, dB / 20) / rms
        >>> stimulus = stimulus * ampl
        >>> n = len(stimulus)
        >>> spec, freqs = comp_spectrum(stimulus, fs, db=False)
        >>> R, R_specific, bark = roughness_dw_freq(spec, freqs)
        >>> plt.plot(bark, R_specific)
        >>> plt.xlabel("Bark axis [Bark]")
        >>> plt.ylabel("Specific roughness, [Asper/Bark]")
        >>> plt.title("Roughness = " + f"{R:.2f}" + " [Asper]")
    """

    # Check input size coherence
    if len(spectrum) != len(freqs):
        raise ValueError("Input spectrum and frequency axis must have the same size !")

    if spectrum.any() < 0:
        raise ValueError(
            "Input must be an amplitude spectrum (use abs() on complex spectrum)."
        )

    # 1D spectrum
    if len(spectrum.shape) == 1:
        nperseg = len(spectrum)
        nseg = 1
        fs = int(2 * nperseg * np.mean(freqs[1:] - freqs[:-1]))

    # 2D spectrum
    elif len(spectrum.shape) > 1:
        nperseg = spectrum.shape[0]
        nseg = spectrum.shape[1]
        # one frequency axis per block
        if len(freqs.shape) > 1:
            fs = int(2 * nperseg * np.mean(freqs[0, 1:] - freqs[0, :-1]))
        # one frequency axis for all the blocks
        elif len(freqs.shape) == 1:
            fs = int(2 * nperseg * np.mean(freqs[1:] - freqs[:-1]))
            freqs = np.tile(freqs, (nseg, 1)).T

    # Initialization of the weighting functions H and g
    hWeight = _H_weighting(2 * nperseg, fs)
    # Aures modulation depth weighting function
    gzi = _gzi_weighting(np.arange(1, 48, 1) / 2)

    if len(spectrum.shape) > 1:
        R = np.empty((nseg))
        R_spec = np.empty((47, nseg))
        for i in range(nseg):
            R[i], R_spec[:, i], bark_axis = _roughness_dw_main_calc(
                spectrum[:, i], freqs[:, i], fs, gzi, hWeight
            )
    else:
        R, R_spec, bark_axis = _roughness_dw_main_calc(
            spectrum, freqs, fs, gzi, hWeight
        )

    return R, R_spec, bark_axis

def _roughness_dw_main_calc(spec, freq_axis, fs, gzi, hWeight):
    """
    Daniel and Weber roughness main calculation

    Parameters
    ----------
    spec : array
        An amplitude or complex spectrum.
    freq_axis : array
        Frequency axis in [Hz].
    fs : integer
        Sampling frequency.
    gzi : array
        gzi weighting function.
    hWeight : array
        H weighting function.

    Returns
    -------
    R : float
        Roughness computed for the given spectrum.

    """
    if len(spec) != len(freq_axis):
        raise ValueError(
            "spectrum and frequency axis should have the same number of points !"
        )

    # convert spectrum to 2-sided
    spec = np.concatenate((spec, spec[len(spec)::-1]))

    n = len(spec)
    # Frequency axis in Bark
    bark_axis = freq2bark(freq_axis)
    # Highest frequency
    nZ = np.arange(1, n//2 + 1, 1)

    # Calculate Zwicker a0 factor (transfer characteristic of the outer and inner ear)
    a0 = np.zeros((n))
    a0[nZ - 1] = db2amp(_ear_filter_coeff(bark_axis), ref=1)
    spec = a0 * spec

    # Conversion of the spec into dB
    module = abs(spec[0:n//2])
    spec_dB = sound_pressure_level(module)

    # Find the audible components within the spec
    threshold = LTQ(bark_axis, reference="roughness")
    audible_index = np.where(spec_dB > threshold)[0]
    # Number of audible frequencies
    n_aud = len(audible_index)

    # --------------------------------- stage 1 ------------------------------------
    # ----------------Creation of the specific excitations functions----------------

    # Terhardt's slopes definition
    # lower slope [dB/Bark]
    s1 = -27
    s2 = np.zeros((n_aud))
    # upper slope [dB/Bark]
    for k in np.arange(0, n_aud, 1):
        s2[k] = min(
            -24
            - (230 / freq_axis[audible_index[k]])
            + (0.2 * spec_dB[audible_index[k]]),
            0,
        )

    # The excitation pattern are calculated for 47 overlapping 1-bark-wide channels
    n_channel = 47
    # Channels number
    zi = np.arange(1, n_channel + 1) / 2
    # Center frequencies for each channel
    zb = bark2freq(zi) * n / fs
    # Minimum excitation level
    minExcitDB = np.interp(zb, nZ, threshold)

    ch_low = np.zeros((n_aud))
    ch_high = np.zeros((n_aud))
    for i in np.arange(0, n_aud):
        # Lower limit of the channel corresponding to each component
        ch_low[i] = np.floor(2 * bark_axis[audible_index[i]]) - 1
        # Higher limit
        ch_high[i] = np.ceil(2 * bark_axis[audible_index[i]]) - 1

    # Creation of the excitation pattern
    slopes = np.zeros((n_aud, n_channel))
    for k in np.arange(0, n_aud):
        levDB = spec_dB[audible_index[k]]
        b = bark_axis[audible_index[k]]
        for j in np.arange(0, int(ch_low[k] + 1)):
            sl = (s1 * (b - ((j + 1) * 0.5))) + levDB
            if sl > minExcitDB[j]:
                slopes[k, j] = db2amp(sl, ref=0.00002)
        for j in np.arange(int(ch_high[k]), n_channel):
            sl = (s2[k] * (((j + 1) * 0.5) - b)) + levDB
            if sl > minExcitDB[j]:
                slopes[k, j] = db2amp(sl, ref=0.00002)

    # Initialization
    hBP = np.zeros((n_channel, n))
    mod_depth = np.zeros((n_channel))

    # Definition of the excitation amplitude
    for i in np.arange(0, n_channel, 1):
        exc = np.zeros((n), dtype=complex)
        for j in np.arange(0, n_aud, 1):
            ind = audible_index[j]
            # the component belongs to the bark window
            if ch_low[j] == i:
                ampl = 1
            elif ch_high[j] == i:
                ampl = 1
            # the component is higher than the bark window
            elif ch_high[j] > i:
                ampl = slopes[j, i + 1] / module[ind]
            # the component is lower than the considered window
            else:
                ampl = slopes[j, i - 1] / module[ind]

            # reconstruction of the spec
            exc[ind] = ampl * spec[ind]

        # The temporal specific excitation functions are obtained by IFFT
        temporal_excitation = np.abs(n * np.real(np.fft.ifft(exc)))
        # ------------------------------- stage 2 --------------------------------------
        # ---------------------modulation depth calculation-----------------------------

        # The fluctuations of the envelope are contained in the low frequency part
        # of the spec of specific excitations in absolute value
        h0 = np.mean(temporal_excitation)
        envelope_spec = np.fft.fft(temporal_excitation - h0)

        # This spec is weighted to model the low-frequency  bandpass
        # characteristic of the roughness on modulation frequency
        envelope_spec = envelope_spec * hWeight[i, :]
        # The time functions of the bandpass filtered envelopes hBPi(t)
        # are calculated via inverse Fourier transform :
        hBP[i, :] = 2 * np.real(np.fft.ifft(envelope_spec))

        # Modulation depth estimation is given by envelope RMS values
        # and excitation functions time average :
        hBPrms = np.sqrt(np.mean(np.power(hBP[i, :], 2)))
        if h0 > 0:
            mod_depth[i] = hBPrms / h0
            if mod_depth[i] > 1:
                mod_depth[i] = 1
        else:
            mod_depth[i] = 0
    # ------------------------------- stage 3 --------------------------------------
    # ----------------roughness calculation with cross correlation------------------

    # Crosscorrelation coefficients between the envelopes of the channels
    # i and i+2 with dz= 1 bark
    ki = np.zeros((47))

    for i in range(0, 45):
        if hBP[i].all() != 0 and hBP[i + 2].all() != 0:
            ki[i] = np.corrcoef(hBP[i, :], hBP[i + 2, :])[0, 1]

    # Specific roughness calculation with gzi the modulation depth weighting
    # function given by Aures
    R_spec = np.empty((47))

    R_spec[0] = gzi[0] * pow(mod_depth[0] * ki[0], 2)
    R_spec[1] = gzi[1] * pow(mod_depth[1] * ki[1], 2)
    for i in np.arange(2, 45):
        R_spec[i] = gzi[i] * pow(mod_depth[i] * ki[i] * ki[i - 2], 2)
    R_spec[45] = gzi[45] * pow(mod_depth[45] * ki[43], 2)
    R_spec[46] = gzi[46] * pow(mod_depth[46] * ki[44], 2)

    # Total roughness calculation with calibration factor of 0.25 given in the article
    # to produce a roughness of 1 asper for a 1-kHz, 60dB tone with carrier frequency
    # of 70 Hz and a modulation depth of 1

    R = 0.25 * sum(R_spec)

    return R, R_spec, zi

def _gzi_weighting(center_freq):
    """Weighting function for the specific roughness given by Aures"""

    gr_x = np.arange(0, 25, 1)
    gr_y = np.array(
        [
            0.15,
            0.26,
            0.38,
            0.47,
            0.54,
            0.65,
            0.76,
            0.83,
            0.90,
            0.98,
            0.98,
            0.90,
            0.80,
            0.70,
            0.62,
            0.54,
            0.49,
            0.43,
            0.39,
            0.35,
            0.30,
            0.30,
            0.30,
            0.30,
            0.30,
        ]
    )

    gzi = np.interp(center_freq, gr_x, gr_y)

    return gzi

def _H_weighting(n, fs):
    """Weighting functions Hi definition for each 1-bark-wide interval i

    The code is based on the article "Psychoacoustical roughness:
    implementation of an optimized model" by Daniel and Weber in 1997.
    H2, H16 and H42 are given (figure 2), the others are derived from them
    in the following way:
        for i = 1,2, ... ,4 (Zi = 0.5,1, ... ,2 Bark)
            H1 = H2 = H3 = H4
        for i = 6,8, ... , 16 (Zi = 3,4, ... ,8 Bark) :
            Hi-1 = Hi and
            Hi is linearly interpolated between H4 and H16
        for i = 17,18,19,20 (Zi = 7.5,8, ... ,lOBark):
            Hi = H16
        for i = 22,24, ... ,42 (Zi = 11,12, ... ,21 Bark):
            Hi-1 = Hi and
            Hi is linearly interpolated between H20 and H42
        for i = 43,44, ... ,47 (Zi = 21.5,22, ... ,23.5 Bark):
            Hi = H42.

    Parameters
    ------------
    N : integer
        size of the full symetrical spectrum
    fs: integer
        sampling frequency
    Outputs
    -------
    H : numpy.array
        47 weighting functions Hi

    """
    cut = 2
    # freq_axis = np.concatenate((np.arange(0,int(n/2),1)*fs/n,np.zeros((int(n/2)))))
    H = np.zeros((47, n))

    # H2, H16 and H42 are given

    H2_x = np.array([0, 17, 23, 25, 32, 37, 48, 67, 90, 114, 171, 206, 247, 294, 358])
    H2_y = np.array(
        [0, 0.8, 0.95, 0.975, 1, 0.975, 0.9, 0.8, 0.7, 0.6, 0.4, 0.3, 0.2, 0.1, 0]
    )
    last = np.floor((358 / fs) * n)
    j = np.arange(cut, last)
    freq = j * fs / n
    H[1, j] = np.interp(freq[j - cut], H2_x, H2_y)

    H5_x = np.array([0, 32, 43, 56, 69, 92, 120, 142, 165, 231, 277, 331, 397, 502])
    H5_y = np.array([0, 0.8, 0.95, 1, 0.975, 0.9, 0.8, 0.7, 0.6, 0.4, 0.3, 0.2, 0.1, 0])
    last = np.floor((502 / fs) * n)
    j = np.arange(cut, last)
    freq = j * fs / n
    H[4, j] = np.interp(freq[j - cut], H5_x, H5_y)

    H16_x = np.array(
        [
            0,
            23.5,
            34,
            47,
            56,
            63,
            79,
            100,
            115,
            135,
            159,
            172,
            194,
            215,
            244,
            290,
            348,
            415,
            500,
            645,
        ]
    )
    H16_y = np.array(
        [
            0,
            0.4,
            0.6,
            0.8,
            0.9,
            0.95,
            1,
            0.975,
            0.95,
            0.9,
            0.85,
            0.8,
            0.7,
            0.6,
            0.5,
            0.4,
            0.3,
            0.2,
            0.1,
            0,
        ]
    )
    last = np.floor((502 / fs) * n)
    j = np.arange(cut, last)
    freq = j * fs / n

    H[15, j] = np.interp(freq[j - cut], H16_x, H16_y)

    H21_x = np.array(
        [
            0,
            19,
            44,
            52.5,
            58,
            75,
            101.5,
            114.5,
            132.5,
            143.5,
            165.5,
            197.5,
            241,
            290,
            348,
            415,
            500,
            645,
        ]
    )
    H21_y = np.array(
        [
            0,
            0.4,
            0.8,
            0.9,
            0.95,
            1,
            0.95,
            0.9,
            0.85,
            0.8,
            0.7,
            0.6,
            0.5,
            0.4,
            0.3,
            0.2,
            0.1,
            0,
        ]
    )
    H[20, j] = np.interp(freq[j - cut], H21_x, H21_y)

    H42_x = np.array(
        [
            0,
            15,
            41,
            49,
            53,
            64,
            71,
            88,
            94,
            106,
            115,
            137,
            180,
            238,
            290,
            348,
            415,
            500,
            645,
        ]
    )
    H42_y = np.array(
        [
            0,
            0.4,
            0.8,
            0.9,
            0.965,
            0.99,
            1,
            0.95,
            0.9,
            0.85,
            0.8,
            0.7,
            0.6,
            0.5,
            0.4,
            0.3,
            0.2,
            0.1,
            0,
        ]
    )
    H[41, j] = np.interp(freq[j - cut], H42_x, H42_y)

    # According to the article we have :

    H[0, :] = H[2, :] = H[3, :] = H[1, :]
    for i in range(5, 15):
        H[i, :] = H[4, :]
    for i in range(16, 20):
        H[i, :] = H[15, :]
    for i in range(21, 41):
        H[i, :] = H[20, :]
    for i in range(42, 47):
        H[i, :] = H[41, :]

    return H

def _ear_filter_coeff(bark_axis: np.ndarray) -> np.ndarray:
    """Zwicker coefficient for the transmission between outer and inner ear

    See E. Zwicker, H. Fastl: Psychoacoustics. Springer,Berlin, Heidelberg, 1990.
    The coefficients are linearly interpolated from the values given in figure 8.18

    Args:
        bark_axis: frequency axis in Bark

    Returns:
        a0tab: coefficients a0 along the given bark axis
    """

    xp = [
        0,
        10,
        12,
        13,
        14,
        15,
        16,
        16.5,
        17,
        18,
        18.5,
        19,
        20,
        21,
        21.5,
        22,
        22.5,
        23,
        23.5,
        24,
        25,
        26,
    ]

    yp = [
        0,
        0,
        1.15,
        2.31,
        3.85,
        5.62,
        6.92,
        7.38,
        6.92,
        4.23,
        2.31,
        0,
        -1.43,
        -2.59,
        -3.57,
        -5.19,
        -7.41,
        -11.3,
        -20,
        -40,
        -130,
        -999,
    ]

    a0tab = np.interp(bark_axis, xp, yp)

    return a0tab