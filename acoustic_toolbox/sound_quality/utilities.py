"""This module includes utility functions for sound quality metrics computation.

Functions:
    LTQ: Return the threshold of hearing level in quiet over bark_axis

"""

import numpy as np

def LTQ(bark_axis: np.ndarray, reference: str = "zwicker") -> np.ndarray:
    """Return the threshold of hearing level in quiet over bark_axis

    Linear interpolation from the data given in E. Zwicker, H. Fastl:
    Psychoacoustics. Springer, Berlin, Heidelberg, 1990. (figure 2.1)
    SPL is given for a free-field condition relative to 2e-5 Pa
    (Threshold for roughness is slightly different)

    Args:
        bark_axis: Frequency axis in bark to compute the threshold
        reference: 'zwicker' or 'roughness'

    Returns:
        threshold: Threshold of hearing level in quiet over bark_axis
    """

    # Make list of minimum excitation (Hearing Treshold)

    if reference == "zwicker":
        HTres_x = np.array(
            [
                2.40445500e-04,
                2.97265560e-04,
                3.83444580e-04,
                4.87665300e-04,
                6.38024300e-04,
                8.26911900e-04,
                1.06166650e-03,
                1.54817010e-03,
                2.08369200e-03,
                2.92606650e-03,
                4.05138200e-03,
                6.02053940e-03,
                9.07457100e-03,
                1.38729700e-02,
                2.19208700e-02,
                3.27319300e-02,
                5.14789440e-02,
                7.68705100e-02,
                1.13174880e-01,
                1.81393830e-01,
                3.22530400e-01,
                4.97813570e-01,
                7.79302600e-01,
                1.26089480e00,
                1.83900010e00,
                2.49687100e00,
                3.30065520e00,
                4.01741500e00,
                4.82492625e00,
                5.38932800e00,
                6.06309500e00,
                6.92502964e00,
                8.12003875e00,
                9.61927600e00,
                1.15144812e01,
                1.26382940e01,
                1.41298833e01,
                1.53680458e01,
                1.68414347e01,
                1.86183590e01,
                1.99594350e01,
                2.10583273e01,
                2.17400030e01,
                2.22243315e01,
                2.25462820e01,
                2.27627940e01,
                2.29925427e01,
                2.31538743e01,
                2.32710993e01,
                2.33580350e01,
                2.34824357e01,
            ]
        )

        HTres_y = np.array(
            [
                73.28456,
                69.49444,
                65.17124,
                61.262524,
                57.471996,
                53.918324,
                50.60151,
                46.27743,
                42.78269,
                39.050854,
                36.08868,
                32.060455,
                28.624102,
                25.48363,
                22.461315,
                20.090572,
                18.015444,
                16.47346,
                15.286756,
                14.158645,
                12.970594,
                12.612313,
                12.07634,
                11.066555,
                10.412693,
                9.108175,
                7.8235803,
                6.4902444,
                5.551555,
                5.00799,
                4.513699,
                5.2524257,
                6.6815033,
                8.505031,
                11.117457,
                12.546872,
                13.827873,
                14.665177,
                15.699439,
                17.867777,
                20.875132,
                24.474821,
                28.814922,
                33.59928,
                38.82787,
                45.191124,
                51.653038,
                58.213753,
                65.02121,
                75.87385,
                89.63695,
            ]
        )

    if reference == "roughness":
        HTres_x = np.array(
            [
                0,
                0.01,
                0.17,
                0.8,
                1,
                1.5,
                2,
                3.3,
                4,
                5,
                6,
                8,
                10,
                12,
                13.3,
                15,
                16,
                17,
                18,
                19,
                20,
                21,
                22,
                23,
                24,
                24.5,
                25,
            ]
        )

        HTres_y = np.array(
            [
                130,
                70,
                60,
                30,
                25,
                20,
                15,
                10,
                8.1,
                6.3,
                5,
                3.5,
                2.5,
                1.7,
                0,
                -2.5,
                -4,
                -3.7,
                -1.5,
                1.4,
                3.8,
                5,
                7.5,
                15,
                48,
                60,
                130,
            ]
        )

    threshold = np.interp(bark_axis, HTres_x, HTres_y)

    return threshold

def bark2freq(bark_axis: np.ndarray) -> np.ndarray:
    """Frequency conversion from Bark to Hertz
    
    This function does the frequency conversion between bark and hertz.
    See reference, coefficients are linearly interpolated from the values given in table 6.1.
    
    Args:
    bark_axis: Bark frequencies to be converted.

    Returns:
        freq_axis: Frequencies converted in Hertz.
                 
    References: 
        H. Fastl and E. Zwicker, Psychoacoustics. Springer Berlin Heidelberg, 2007. doi: [10.1007/978-3-540-68888-4](https://doi.org/10.1007/978-3-540-68888-4).
    """

    xp = np.arange(0, 25, 0.5)

    yp = np.array(
        [
            0,
            50,
            100,
            150,
            200,
            250,
            300,
            350,
            400,
            450,
            510,
            570,
            630,
            700,
            770,
            840,
            920,
            1000,
            1080,
            1170,
            1270,
            1370,
            1480,
            1600,
            1720,
            1850,
            2000,
            2150,
            2320,
            2500,
            2700,
            2900,
            3150,
            3400,
            3700,
            4000,
            4400,
            4800,
            5300,
            5800,
            6400,
            7000,
            7700,
            8500,
            9500,
            10500,
            12000,
            13500,
            15500,
            20000,
        ]
    )

    return np.interp(bark_axis, xp, yp)

def freq2bark(freq_axis: np.ndarray) -> np.ndarray:
    """Frequency conversion from Bark to Hertz
    
    This function does the frequency conversion between bark and hertz.
    See reference, coefficients are linearly interpolated from the values given in table 6.1.
    
    Args:
        freq_axis: Frequencies converted in Hertz.
        
    Returns:
        bark_axis: Bark frequencies to be converted.
                 
    References:
        H. Fastl and E. Zwicker, Psychoacoustics. Springer Berlin Heidelberg, 2007. doi: [10.1007/978-3-540-68888-4](https://doi.org/10.1007/978-3-540-68888-4).
    """

    xp = np.array(
        [
            0,
            50,
            100,
            150,
            200,
            250,
            300,
            350,
            400,
            450,
            510,
            570,
            630,
            700,
            770,
            840,
            920,
            1000,
            1080,
            1170,
            1270,
            1370,
            1480,
            1600,
            1720,
            1850,
            2000,
            2150,
            2320,
            2500,
            2700,
            2900,
            3150,
            3400,
            3700,
            4000,
            4400,
            4800,
            5300,
            5800,
            6400,
            7000,
            7700,
            8500,
            9500,
            10500,
            12000,
            13500,
            15500,
            20000,
        ]
    )
    yp = np.arange(0, 25, 0.5)
    return np.interp(freq_axis, xp, yp)

def db2amp(dB: np.ndarray, ref: float=1) -> np.ndarray:
    """Linearisation of a SPL level in dB
    
    This function linearizes a dB level into a sound pressure amplitude.

    Args:
        dB: dB values to be converted.
        ref: Reference value.
        
    Returns:
        amp: Linearized amplitude values.
    """
    if ref == 0:
        raise ValueError("Reference must be different from 0")

    return np.power(10, 0.05 * dB) * ref