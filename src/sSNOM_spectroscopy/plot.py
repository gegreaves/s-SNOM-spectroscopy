import matplotlib.pyplot as plt
import numpy as np


def plot_spectrum(THzSpectrum, ax=None, harmonics=None, frequency_range=None,
                  fit_range=None, **kwargs):
    """
    Plot the THz spectrum.

    Parameters:
    - THzSpectrum: An instance of the THzSpectrum class.
    - ax: A matplotlib Axes object. If None, a new figure and axes is created.

    Returns:
    - ax: The matplotlib Axes object containing the plot.
    """

    if ax is None:
        fig, (ax_amp, ax_phase) = plt.subplots(2, 1, sharex=True)
    else:
        fig = ax[0].figure
        ax_amp = ax[0]
        ax_phase = ax[1]

    if harmonics is None:
        harmonics = [0, 1, 2, 3, 4, 5]
    elif isinstance(harmonics, int):
        harmonics = [harmonics]
    amplitude = THzSpectrum.amplitude

    label_ext = kwargs.pop("label", "")  # take label out
    title = kwargs.pop("title", "THz Spectrum")  # take title out
    if fit_range is not None:
        phase = THzSpectrum.corrected_phase(fit_range)
    else:
        phase = THzSpectrum.unwrapped_phase

    for n in harmonics:
        label_prefix = f'n={n} - ' if len(harmonics) > 1 else ''
        ax_amp.plot(THzSpectrum.data['Frequency'],
                    amplitude[f'O{n}'], label=f'{label_prefix}{label_ext}',
                    **kwargs)
        ax_phase.plot(THzSpectrum.data['Frequency'],
                      phase[f'O{n}'], label=f'{label_prefix}{label_ext}',
                      **kwargs)
    ax_amp.set_ylabel('Amplitude (a.u.)')
    ax_amp.set_title(title)
    ax_phase.set_xlabel('Frequency (THz)')
    ax_phase.set_ylabel('Phase (rad)')
    # ax_phase.set_title('THz Spectrum - Phase')

    ax_amp.legend()

    return fig, ax


def plot_waveform(THzWaveform, ax=None, harmonics=None, **kwargs):
    """
    Plot the THz waveform.

    Parameters:
    - THzWaveform: An instance of the THzWaveform class.
    - ax: A matplotlib Axes object. If None, a new figure and axes is created.

    Returns:
    - ax: The matplotlib Axes object containing the plot.
    """

    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure

    if harmonics is None:
        harmonics = [0, 1, 2, 3, 4, 5]
    elif isinstance(harmonics, int):
        harmonics = [harmonics]

    label_ext = kwargs.pop("label", "")  # take label out
    title = kwargs.pop("title", "THz Waveform")  # take title out

    for n in harmonics:
        label_prefix = f'n={n} - ' if len(harmonics) > 1 else ''
        ax.plot(THzWaveform.data['Time (ps)'],
                np.real(THzWaveform.data[f'O{n}']),
                label=f'{label_prefix}{label_ext}', **kwargs)
    ax.set_xlabel('Time (ps)')
    ax.set_ylabel('Sampled waveform (a.u.)')
    ax.set_title(title)

    ax.legend()

    return fig, ax


def plot_window(window, ax=None, **kwargs):
    """
    Plot the window function.

    Parameters:
    - window: The window function to be plotted.
    - ax: A matplotlib Axes object. If None, a new figure and axes is created.

    Returns:
    - ax: The matplotlib Axes object containing the plot.
    """

    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure

    ax.plot(window['Time (ps)'], window['Window'], **kwargs)
    ax.set_xlabel('Time (ps)')
    ax.set_ylabel('Window Value')
    ax.set_title('Window Function')

    return fig, ax


def plot_interferogram(Interferogram, ax=None, harmonics=None, **kwargs):
    """
    Plot the nanoFTIR interferogram.

    Parameters:
    - Interferogram: An instance of the Interferogram class.
    - ax: A matplotlib Axes object. If None, a new figure and axes is created.

    Returns:
    - ax: The matplotlib Axes object containing the plot.
    """

    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure

    if harmonics is None:
        harmonics = [0, 1, 2, 3, 4, 5]
    elif isinstance(harmonics, int):
        harmonics = [harmonics]

    label_ext = kwargs.pop("label", "")  # take label out
    title = kwargs.pop("title", "Interferogram")  # take title out

    for n in harmonics:
        label_prefix = f'n={n} - ' if len(harmonics) > 1 else ''
        ax.plot(Interferogram.data['M'],
                np.real(Interferogram.data[f'O{n}']),
                label=f'{label_prefix}{label_ext}', **kwargs)
    ax.set_xlabel('M (a.u.)')
    ax.set_ylabel('Sampled interferogram (a.u.)')
    ax.set_title(title)

    ax.legend()

    return fig, ax
