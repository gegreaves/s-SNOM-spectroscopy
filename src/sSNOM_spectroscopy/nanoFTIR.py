import numpy as np
import pandas as pd

from . import load, plot, transforms


class Interferogram:
    def __init__(self, data, metadata):
        self.data = data
        self.metadata = metadata

    @classmethod
    def from_file(cls, filename):
        # Load the data and metadata from the file
        data, metadata = load.load_neaspec_file(filename)

        # convert amp and phase into complex representation
        data = transforms.amp_phase_to_complex(data)

        # interpolate the data to a new M array
        data = transforms.interpolate_M(data)

        # average the data based on position and M
        data = transforms.average(data, groupby_columns=['Row', 'Column', 'M'])

        # convert M to t
        data = transforms.M_to_t(data)

        return cls(data, metadata)

    def plot(self, ax=None, harmonics=None, **kwargs):
        return plot.plot_interferogram(self, ax=ax, harmonics=harmonics, **kwargs)

    def apodise(self, window_type='tukey', alpha=None):
        """
        Apodise the interferogram data using a specified window function.

        Parameters:
        window_type (str): Window function to apply. Default is 'tukey'.

        Returns:
        Interferogram: A new Interferogram instance with apodised data.
        window: The window function applied to the data.
        """
        apodised_data, window = transforms.apodise(self.data,
                                                   window_type=window_type,
                                                   alpha=alpha)
        return Interferogram(apodised_data, self.metadata), window

    def FFT(self):
        """
        Compute the Fast Fourier Transform (FFT) of the interferogram data.

        Returns:
        Spectrum: A new Spectrum instance containing the FFT data.
        """
        fft_data = transforms.FFT(self.data)
        return Spectrum(fft_data, self.metadata)


class Spectrum:
    def __init__(self, data, metadata):
        self.data = data
        self.metadata = metadata

    @classmethod
    def from_file(cls, filename):
        # Load the data and metadata from the file
        data, metadata = load.load_neaspec_file(filename)

        # convert amp and phase into complex representation
        data = transforms.amp_phase_to_complex(data)

        return cls(data, metadata)

    def plot(self, ax=None, harmonics=None, **kwargs):
        return plot.plot_nanoFTIR_spectrum(self, ax=ax, harmonics=harmonics, **kwargs)