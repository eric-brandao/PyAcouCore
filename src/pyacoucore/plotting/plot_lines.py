import numpy as np
import matplotlib.pyplot as plt

def give_me_an_ax(figshape = (1, 1), figsize = (6,3)):
    """ return me a default matplotlib ax
    """
    fig, ax = plt.subplots(figsize = figsize,
                           nrows = figshape[0], ncols = figshape[1],
                           squeeze = False)
    return fig, ax


def plot_1d_curve(xdata, ydata, ax, xlims = None, ylims = None, 
                  color = 'tab:blue', linewidth = 1.5, marker = None, 
                  linestyle = '-', alpha = 1.0, label = None,
                  xlabel = None, ylabel = None,
                  linx = True, liny = True, xticks = None):
    """ plots 1d curve
    """
    # Set defaults
    if xlims is None:
        xlims = xdata.min(), xdata.max()
    if ylims is None:
        ylims = ydata.min(), ydata.max()
    if linx and liny:
        ax.plot(xdata, ydata, color = color, linewidth = linewidth, 
                linestyle = linestyle, alpha = alpha, label = label)
    elif ~linx and liny:
        ax.semilogx(xdata, ydata, color = color, linewidth = linewidth, 
                linestyle = linestyle, alpha = alpha, label = label)
    elif linx and ~liny:
        ax.semilogy(xdata, ydata, color = color, linewidth = linewidth, 
                linestyle = linestyle, alpha = alpha, label = label)
    else:
        ax.loglog(xdata, ydata, color = color, linewidth = linewidth, 
                linestyle = linestyle, alpha = alpha, label = label)
    ax.grid(linestyle = '--')
    if label is not None:
        ax.legend()
    if xticks is not None:
        xlabels = [str(num) for num in xticks]
        ax.set_xticks(xticks, xlabels)
        ax.minorticks_off()
    
    ax.set_xlim(xlims)
    ax.set_ylim(ylims)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    return ax

def plot_time(fs, sig, ax = None, xlims = None, ylims = None, 
              color = 'tab:blue', linewidth = 1.5, linestyle = '-',
              alpha = 1.0, label = None):
    """ plot time signals (single channel)
    
    fs : int
        Sampling rate
    sig : numpy1dArray
        Signal in time dommain - single channel    
    """
    # Create axis if axis is None
    if ax is None:
        _, ax = give_me_an_ax()
        ax = ax[0,0]
    n_samples = len(sig)
    time = np.linspace(0, (n_samples-1)/fs, n_samples)
    plot_1d_curve(time, sig, ax, xlims = xlims, ylims = ylims,
                  color = color, linewidth = linewidth, 
                  linestyle = linestyle, alpha = alpha, 
                  label = label, xlabel = "Time [s]", ylabel = "Amplitude",
                  linx = True, liny = True)
    return ax

def plot_spk_mag(freq, spk, ax = None, xlims = None, ylims = None, 
              color = 'tab:blue', linewidth = 1.5, linestyle = '-',
              alpha = 1.0, label = None):
    """ plot magnitude spectrum of signals in dB (single channel)
    
    freq : numpy1dArray
        frequency vector
    spk_mag : numpy1dArray
        spectrum   
    """
    # Create axis if axis is None
    if ax is None:
        _, ax = give_me_an_ax()
        ax = ax[0,0]
    spk_mag_dB = 20*np.log10(np.abs(spk)) 
    plot_1d_curve(freq, spk_mag_dB, ax, xlims = xlims, ylims = ylims,
                  color = color, linewidth = linewidth, 
                  linestyle = linestyle, alpha = alpha, 
                  label = label, xlabel = "Frequency [Hz]", ylabel = "Magnitude [dB]",
                  linx = False, liny = True)
    return ax

def plot_spk_mag_pha(freq, spk, ax = None, xlims = None, ylims = None, 
              color = 'tab:blue', linewidth = 1.5, linestyle = '-',
              alpha = 1.0, label = None):
    """ plot spectrum of signals Magnitude and phase (single channel)
    
    freq : numpy1dArray
        frequency vector
    spk_mag : numpy1dArray
        spectrum   
    """
    # Create axis if axis is None
    if ax is None:
        _, ax = give_me_an_ax(figshape = (1, 2), figsize = (10,3))

    spk_mag_dB = 20*np.log10(np.abs(spk))
    spk_pha = np.rad2deg(np.angle(spk))
    # plot mag
    plot_1d_curve(freq, spk_mag_dB, ax[0,0], xlims = xlims, ylims = ylims,
                  color = color, linewidth = linewidth, 
                  linestyle = linestyle, alpha = alpha, 
                  label = label, xlabel = "Frequency [Hz]", ylabel = "Magnitude [dB]",
                  linx = False, liny = True)
    # plot phase
    plot_1d_curve(freq, spk_pha, ax[0,1], xlims = xlims, ylims = ylims,
                  color = color, linewidth = linewidth, 
                  linestyle = linestyle, alpha = alpha, 
                  label = label, xlabel = "Frequency [Hz]", ylabel = "Phase [deg.]",
                  linx = False, liny = True)    
    return ax

def plot_spk_re_imag(freq, spk, ax = None, xlims = None, ylims = None, 
              color = 'tab:blue', linewidth = 1.5, linestyle = '-',
              alpha = 1.0, label = None, figsize = (10,3)):
    """ plot spectrum of signals Real and Imag (single channel)
    
    freq : numpy1dArray
        frequency vector
    spk_mag : numpy1dArray
        spectrum   
    """
    # Create axis if axis is None
    if ax is None:
        _, ax = give_me_an_ax(figshape = (2, 1), figsize = figsize)

    spk_re = np.real(spk)
    spk_im = np.imag(spk)
    # plot real
    plot_1d_curve(freq, spk_re, ax[0,0], xlims = xlims, ylims = ylims,
                  color = color, linewidth = linewidth, 
                  linestyle = linestyle, alpha = alpha, 
                  label = label, xlabel = "Frequency [Hz]", ylabel = "Real [-]",
                  linx = False, liny = True, 
                  xticks = [16, 31.5, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000])
    # plot imag
    plot_1d_curve(freq, spk_im, ax[ax.shape[0]-1,ax.shape[1]-1], 
                  xlims = xlims, ylims = ylims,
                  color = color, linewidth = linewidth, 
                  linestyle = linestyle, alpha = alpha, 
                  label = label, xlabel = "Frequency [Hz]", ylabel = "Imag. [-]",
                  linx = False, liny = True, 
                  xticks = [16, 31.5, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000])    
    return ax

def plot_absorption(freq, abs_coeff, ax = None, xlim = None, ylim = None, 
                    color = 'tab:blue', linewidth = 1.5, linestyle = '-',
                    alpha = 1.0, label = None):
    """ Plot absorption coefficient
    
    Parameters
    ----------
    ax : matplotlib axes or None
    """    
    # Create axis if axis is None
    if ax is None:
        _, ax = give_me_an_ax()
        ax = ax[0,0]
    
    plot_1d_curve(freq, abs_coeff, ax, xlims = xlim, ylims = ylim,
                  color = color, linewidth = linewidth, 
                  linestyle = linestyle, alpha = alpha, 
                  label = label, xlabel = "Frequency [Hz]", 
                  ylabel = r"$\alpha$  [-]",
                  linx = False, liny = True, 
                  xticks = [31.5, 63, 125, 250, 500, 1000, 2000, 4000])
    return ax

def plot_absorption_theta(theta, abs_coeff, ax = None, xlim = None, ylim = None,
                          color = 'tab:blue', linewidth = 1.5, linestyle = '-',
                          alpha = 1.0, label = None):
    """ Plot absorption coefficient as a function of the incidence angle
    
    Parameters
    ----------
    ax : matplotlib axes or None
    """    
    # Create axis if axis is None
    if ax is None:
        _, ax = give_me_an_ax()
        ax = ax[0,0]
    
    plot_1d_curve(theta, abs_coeff, ax, ylims = (-0.2, 1.2), xlims = xlim,
                  color = color, linewidth = linewidth, 
                  linestyle = linestyle, alpha = alpha, 
                  label = label, xlabel = r"$\theta$ [deg]", ylabel = r"$\alpha$  [-]",
                  linx = True, liny = True, xticks = np.arange(0, 105, 15))
    return ax

### Function to make spk plots
def plot_spk(freq, spk_in_sources, ref = 1.0, legendon = True, title='Spectrum'):
    '''
    This function is used to make plots of the spectrum of pressure or
    particle velocity
    '''
    fig, axs = plt.subplots(2,1)
    for js, spk_mtx in enumerate(spk_in_sources):
        # print('outer loop: {}'.format(js+1))
        # print(spk_mtx.shape)
        for jrec, spk in enumerate(spk_mtx[0:5,:]):
            # print('inner loop: {}'.format(js+1))
            leg = 'source ' + str(js+1) + ' receiver ' + str(jrec+1)
            axs[0].semilogx(freq, 20 * np.log10(np.abs(spk) / ref), label = leg)
            axs[1].semilogx(freq, np.rad2deg(np.angle(spk)), label=leg)
            # axs[0].semilogx(self.controls.freq, np.abs(p_spk), label = leg)
    axs[0].grid(linestyle = '--', which='both')
    if legendon:
        axs[0].legend(loc = 'best')
    axs[0].set(ylabel = '|H(f)| [dB]')
    axs[0].set(title = title)
    # axs[0].set(ylim = dblimq)
    axs[1].grid(linestyle = '--', which='both')
    axs[1].set(xlabel = 'Frequency [Hz]')
    axs[1].set(ylabel = 'phase [-]')
    plt.setp(axs, xticks=[50, 100, 500, 1000, 5000, 10000],
    xticklabels=['50', '100', '500', '1000', '5000', '10000'])
    plt.setp(axs, xlim=(0.8 * freq[0], 1.2*freq[-1]))
    # plt.show()

### Function to compare spectrums
def compare_spk(freq, *spks, ref = 1.0):
    '''
    This function is used to compare spectrums of pressure or
    particle velocity
    '''
    fig, axs = plt.subplots(2,1)
    for spk_dict in spks:
        spk_leg = list(spk_dict.keys())[0]
        spk = spk_dict[spk_leg]
        axs[0].semilogx(freq, 20 * np.log10(np.abs(spk) / ref), label = spk_leg)
        axs[1].semilogx(freq, np.angle(spk), label = spk_leg)
    axs[0].grid(linestyle = '--', which='both')
    axs[0].legend(loc = 'best')
    axs[0].set(ylabel = '|p(f)| [dB]')
    axs[1].grid(linestyle = '--', which='both')
    axs[1].set(xlabel = 'Frequency [Hz]')
    axs[1].set(ylabel = 'phase [-]')
    plt.setp(axs, xticks=[50, 100, 500, 1000, 5000, 10000],
    xticklabels=['50', '100', '500', '1000', '5000', '10000'])
    plt.setp(axs, xlim=(0.8 * freq[0], 1.2*freq[-1]))
    plt.show()

### Function to compare spectrums
def compare_alpha(*alphas, title = 'absorption comparison', freq_max=4000,
    save = False, path = '', fname = '', figsize=(6, 6)):
    """ Compare the absorption coefficients of several estimations

    Parameters
        ----------
        *alphas : dictionary
            dictionary containing sample information
            alpha = {
                'freq' : freq vec (1darray)
                'label' : label of the data (str)
                'color' : color of fig (str - matplotlib compatible)
                'linewidth' : width of line (double - matplotlib compatible)
                'linetype' : type of line (str - matplotlib compatible)
            }
        freq_max : float
            maximum frequency of the graph
        title : str
            title of graph
        save : bool
                    Whether to save or not the figure. PDF file with simple standard name
        path : str
            Path to save the figure file
        fname : str
            File name to save the figure file
        figsize : tuple
            size of the figure
    """
    SMALL_SIZE = 14
    BIGGER_SIZE = 16
    #plt.rcParams.update({'font.size': 10})
    plt.rcParams.update({'font.family': 'sans-serif'})
    plt.rc('legend', fontsize=SMALL_SIZE)
    #plt.rc('title', fontsize=SMALL_SIZE)
    plt.rc('font', size=BIGGER_SIZE)          # controls default text sizes
    plt.rc('axes', titlesize=BIGGER_SIZE)     # fontsize of the axes title
    plt.rc('axes', labelsize=BIGGER_SIZE)    # fontsize of the x and y labels
    plt.rc('xtick', labelsize=BIGGER_SIZE)    # fontsize of the tick labels
    plt.rc('ytick', labelsize=BIGGER_SIZE)    # fontsize of the tick labels
    plt.rc('figure', titlesize=BIGGER_SIZE)


    plt.figure(figsize=figsize)
    plt.title(title)
    for alpha_dict in alphas:
        alpha_color = alpha_dict['color']
        alpha_lw = alpha_dict['linewidth']
        try:
            alpha_lt = alpha_dict['linetype']
        except:
            alpha_lt = '-'
        freq_leg = list(alpha_dict.keys())[0]
        alpha_leg = list(alpha_dict.keys())[1]
        freq = alpha_dict[freq_leg]
        alpha = alpha_dict[alpha_leg]
        plt.semilogx(freq, alpha, alpha_lt, color = alpha_color, label = alpha_leg, linewidth = alpha_lw)
    plt.grid(linestyle = '--', which='both')
    plt.xscale('log')
    plt.legend(loc = 'best')
    plt.xticks([50, 100, 500, 1000, 2000, 4000, 8000, 10000],
        ['50', '100', '500', '1k', '2k', '4k', '8k', '10k'])
    plt.xlabel('Frequency [Hz]')
    plt.ylabel(r'$\alpha$ [-]')
    plt.ylim((-0.2, 1.2))
    plt.xlim((80, freq_max))
    plt.tight_layout()
    if save:
        filename = path + fname
        plt.savefig(fname = filename, format='pdf')
    
    # plt.show()

### Function to compare impedances
def compare_zs(*zs, title = 'surface impedance comparison', freq_max=4000, save = False, path = '', fname = ''):
    '''
    This function is used to compare the absorption coefficients of several estimations
    '''
    SMALL_SIZE = 14
    BIGGER_SIZE = 16
    #plt.rcParams.update({'font.size': 10})
    plt.rcParams.update({'font.family': 'serif'})
    plt.rc('legend', fontsize=SMALL_SIZE)
    #plt.rc('title', fontsize=SMALL_SIZE)
    plt.rc('font', size=BIGGER_SIZE)          # controls default text sizes
    plt.rc('axes', titlesize=BIGGER_SIZE)     # fontsize of the axes title
    plt.rc('axes', labelsize=BIGGER_SIZE)    # fontsize of the x and y labels
    plt.rc('xtick', labelsize=BIGGER_SIZE)    # fontsize of the tick labels
    plt.rc('ytick', labelsize=BIGGER_SIZE)    # fontsize of the tick labels
    plt.rc('figure', titlesize=BIGGER_SIZE)
    fig, axs = plt.subplots(2,1)
    for zs_dict in zs:
        zs_color = zs_dict['color']
        zs_lw = zs_dict['linewidth']
        try:
            zs_lt = zs_dict['linetype']
        except:
            zs_lt = '-'
        freq_leg = list(zs_dict.keys())[0]
        zs_leg = list(zs_dict.keys())[1]
        freq = zs_dict[freq_leg]
        zs = zs_dict[zs_leg]
        axs[0].semilogx(freq, np.real(zs), zs_color, linewidth = zs_lw, linestyle = zs_lt)
        axs[1].semilogx(freq, np.imag(zs), zs_color, label = zs_leg, linewidth = zs_lw, linestyle = zs_lt)
        # plt.semilogx(freq, alpha, alpha_color, label = alpha_leg, linewidth = alpha_lw)
    axs[0].grid(linestyle = '--', which='both')
    axs[0].set(ylabel = 'Re{Zs} [-]')
    axs[0].set(ylim = (0.0, 3.0))
    axs[0].set(title = title)
    plt.setp(axs[0], xticks=[50, 100, 500, 1000, 2000, 4000, 8000, 10000], 
        xticklabels=['50', '100', '500', '1k', '2k', '4k', '8k', '10k'])
    axs[1].grid(linestyle = '--', which='both')
    axs[1].set(xlabel = 'Frequency [Hz]')
    axs[1].set(ylabel = 'Im{Zs} [-]')
    axs[1].set(ylim = (-20.0, 5.0))
    # axs[1].legend(loc = 'lower right')
    plt.setp(axs[1], xticks=[50, 100, 500, 1000, 2000, 4000, 8000, 10000], 
        xticklabels=['50', '100', '500', '1k', '2k', '4k', '8k', '10k'])
    # plt.xticks([50, 100, 500, 1000, 4000, 6000, 10000],
    #     ['50', '100', '500', '1k', '4k', '6k', '10k'])
    plt.xlabel('Frequency [Hz]')
    # plt.xlim((0.8 * freq[0], freq_max))
    plt.setp(axs[0], xlim = (0.8 * freq[0], freq_max))
    plt.setp(axs[1], xlim = (0.8 * freq[0], freq_max))
    plt.setp(axs[1], ylim = (-30, 5))
    plt.tight_layout()
    if save:
        filename = path + fname
        plt.savefig(fname = filename, format='pdf')
    # plt.show()