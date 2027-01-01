import argparse # reads the options typed after the command, such as --length 9
import os # used to create the results folder and check that files exist
import numpy as np # fundamental library for numerical operations such as arrays, FFT, noise generation, etc
import matplotlib # plotting library. The backend is picked in main(), before any plot is made
import matplotlib.pyplot as plt # import sub library for plotting in matplotlib
from scipy import signal # signal processing library
import soundfile as sf # library to read and write .wav audio files, supports many formats

CLEAN_FILE = 'samples/clean_audio.wav' # the recording that's used if no other file is given
RESULTS = 'results'                    # folder for the plots and audio this script makes
LENGTHS = np.arange(1, 102, 2)         # filter lengths tried in the sweep: 1, 3, 5, ..., 101


# =============== SOUND ===============
def load_audio(audio_file):
    # signal_clean contains audio sample amplitudes
    # sample rate in Hz (samples per second)
    signal_clean, sample_rate = sf.read(audio_file)

    # some audio files are stereo (2 channels) so convert stereo to mono by averaging both channels
    # this ensures the signal is 1D and compatible with our simple filter
    if signal_clean.ndim == 2:
        signal_clean = signal_clean.mean(axis=1)
    return signal_clean, sample_rate


def demo_tune(sample_rate=44100):
    # a short plucked-string tune, so the project can be tried without a recording (Karplus-Strong method)
    # each note is a burst of noise going around a loop that is one cycle long
    # every time around, neighboring samples are averaged, so the string loses its brightness first
    # that average is a 2-point moving average, the same kind of filter this project is about
    rng = np.random.default_rng(7)
    first = [(0.3, 45), (0.5, 52), (0.7, 57), (0.9, 60), (1.1, 64), (1.5, 60), (1.7, 57)]   # (start in seconds, note number)
    second = [(3.0, 41), (3.2, 48), (3.4, 53), (3.6, 57), (3.8, 60), (4.2, 64), (4.4, 57)]
    tune = np.zeros(6 * sample_rate)

    for notes, stop in ((first, 2.15), (second, 5.4)):
        for start, note in notes:
            cycle = sample_rate / (440 * 2 ** ((note - 69) / 12))   # samples in one cycle of this note
            whole = int(cycle - 0.5)
            part = cycle - 0.5 - whole                              # leftover fraction of a sample, keeps the note in tune
            loop = np.zeros(whole + 3)                              # y[n] = burst[n] + average of the samples one cycle ago
            loop[0] = 1
            loop[whole:] = -0.996 * np.convolve([0.5, 0.5], [1 - part, part])

            n = np.arange(len(tune) - int(start * sample_rate))
            burst = np.zeros(len(n))
            burst[:whole] = signal.lfilter([0.0625], [1, -1.5, 0.5625], rng.uniform(-1, 1, whole))   # softened, like a gentle pick
            damp = 0.9993 ** np.maximum(0, n - (stop - start) * sample_rate)                # a hand laid on the strings
            tune[-len(n):] += signal.lfilter([1], loop, burst) * damp

    return 0.8 * tune / np.max(np.abs(tune)), sample_rate


def add_noise(signal_clean, noise_amp, unit_noise):
    # unit_noise is random numbers with mean 0 and standard deviation of 1
    # noise_amp controls loudness of background static, higher values make noise louder
    # clip the noisy signal to [-1, 1] to ensure audio remains valid for .wav files & prevent distortion
    return np.clip(signal_clean + noise_amp * unit_noise, -1.0, 1.0)


# =============== FILTERS ===============
def make_filter(kind, N, cutoff, sample_rate):
    # returns the impulse response h[n] of the filter: N weights that add up to 1
    if kind == 'average':
        return np.ones(N) / N   # moving average; h[n] = 1/N for n = 0, 1, ..., N-1
    return signal.firwin(N, cutoff, fs=sample_rate, window='hamming')   # windowed sinc: sharper edge at the cutoff


def apply_filter(x, h):
    # convolution slides the weights along the signal, mode='same' keeps the original length
    return np.clip(np.convolve(x, h, mode='same'), -1.0, 1.0)


# =============== MEASUREMENTS ===============
def snr(signal_clean, other):
    # signal-to-noise ratio in dB: power of the clean signal over the power of everything that differs from it
    error = np.mean((other - signal_clean) ** 2)
    return np.inf if error == 0 else 10 * np.log10(np.mean(signal_clean ** 2) / error)


def sweep(signal_clean, signal_noisy, kind, cutoff, sample_rate):
    # tries every filter length and measures how close each result is to the clean signal
    return np.array([snr(signal_clean, apply_filter(signal_noisy, make_filter(kind, N, cutoff, sample_rate))) for N in LENGTHS])


def spectrum_db(x, sample_rate):
    # FFT magnitude in dB for the positive frequencies. The small number avoids taking the log of 0
    freqs = np.fft.rfftfreq(len(x), 1 / sample_rate)
    return freqs, 20 * np.log10(np.abs(np.fft.rfft(x)) + 1e-12)


def average_spectrum_db(x, sample_rate):
    # splits the signal into short slices and averages their spectra (Welch's method), for a smoother curve
    freqs, power = signal.welch(x, sample_rate, nperseg=min(2048, len(x)), scaling='spectrum')
    return freqs, 10 * np.log10(power + 1e-12)


def outline(x, columns=1000):
    # lowest and highest sample in each of 1000 pieces. Looks the same as plotting every sample, but draws much faster
    size = max(1, len(x) // columns)
    pieces = x[:len(x) // size * size].reshape(-1, size)
    return np.column_stack((pieces.min(axis=1), pieces.max(axis=1))).ravel()


# =============== SAVED PLOTS ===============
def save_comparison(name, left, right, left_title, right_title, xlabel, ylabel, ylim=None):
    # two plots side by side with the same scales. left and right are (x values, y values)
    plt.figure(figsize=(14, 4))
    for place, (x, y), title in ((1, left, left_title), (2, right, right_title)):
        plt.subplot(1, 2, place)
        plt.plot(x, y)
        plt.title(title)
        plt.xlabel(xlabel)
        if place == 1:
            plt.ylabel(ylabel)
        plt.ylim(ylim)
        plt.grid(True)
    plt.tight_layout()
    plt.savefig(f'{RESULTS}/{name}.png')
    plt.close()   # close figure to free memory
    print(f"Saved {RESULTS}/{name}.png")


def save_results(signal_clean, signal_noisy, signal_filtered, sample_rate, options):
    os.makedirs(RESULTS, exist_ok=True)
    signals = {'clean': signal_clean, 'noisy': signal_noisy, 'filtered': signal_filtered}

    for name, x in signals.items():
        sf.write(f'{RESULTS}/{name}_audio.wav', x, sample_rate)
        print(f"Saved {RESULTS}/{name}_audio.wav")

    index = np.arange(len(signal_clean))
    for other in ('noisy', 'filtered'):
        save_comparison(f'time-domain-clean-vs-{other}', (index, signal_clean), (index, signals[other]),
                        'Time-Domain: Clean Signal', f'Time-Domain: {other.capitalize()} Signal', 'Sample Index', 'Amplitude', (-1.0, 1.0))
        save_comparison(f'frequency-domain-clean-vs-{other}', spectrum_db(signal_clean, sample_rate), spectrum_db(signals[other], sample_rate),
                        'Frequency-Domain: Clean Signal', f'Frequency-Domain: {other.capitalize()} Signal', 'Frequency (Hz)', 'Magnitude (dB)')

    # how the filter length changes the result
    scores = sweep(signal_clean, signal_noisy, options.filter, options.cutoff, sample_rate)
    plt.figure(figsize=(8, 4))
    plt.plot(LENGTHS, scores)
    plt.axhline(snr(signal_clean, signal_noisy), color='gray', linestyle='--', label='Before filtering')
    plt.plot(LENGTHS[np.argmax(scores)], scores.max(), 'o', label=f'Best length: {LENGTHS[np.argmax(scores)]}')
    plt.title('Filter Length Sweep')
    plt.xlabel('Filter Length N (samples)')
    plt.ylabel('SNR (dB)')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f'{RESULTS}/filter-length-sweep.png')
    plt.close()
    print(f"Saved {RESULTS}/filter-length-sweep.png")


# =============== INTERACTIVE WINDOW ===============
class FilterWindow:
    # one window with sliders. Everything is worked out again whenever a slider moves
    COLORS = {'Clean': 'tab:blue', 'Noisy': 'tab:orange', 'Filtered': 'tab:green'}

    def __init__(self, signal_clean, sample_rate, unit_noise, options):
        from matplotlib.widgets import Button, RadioButtons, Slider
        self.clean, self.rate, self.unit_noise = signal_clean, sample_rate, unit_noise

        self.fig = plt.figure(figsize=(13, 7.5))
        self.wave = self.fig.add_axes([0.06, 0.60, 0.42, 0.33])
        self.freq = self.fig.add_axes([0.55, 0.60, 0.42, 0.33])
        self.zoom = self.fig.add_axes([0.06, 0.21, 0.42, 0.28])
        self.sweep = self.fig.add_axes([0.55, 0.21, 0.42, 0.28])

        self.N = Slider(self.fig.add_axes([0.13, 0.09, 0.24, 0.03]), 'Filter length N ', 1, 101, valinit=options.length, valstep=1)
        self.noise = Slider(self.fig.add_axes([0.13, 0.05, 0.24, 0.03]), 'Noise ', 0, 0.2, valinit=options.noise, valfmt='%.3f')
        self.cutoff = Slider(self.fig.add_axes([0.13, 0.01, 0.24, 0.03]), 'Sinc cutoff ', 500, min(16000, sample_rate * 0.49), valinit=options.cutoff, valfmt='%d Hz')
        self.kind = RadioButtons(self.fig.add_axes([0.47, 0.015, 0.15, 0.11]), ('Moving average', 'Windowed sinc'), active=0 if options.filter == 'average' else 1)

        # the play buttons need the optional sounddevice library
        self.buttons = []
        try:
            import sounddevice
            self.player = sounddevice
            for i, name in enumerate(('Clean', 'Noisy', 'Filtered', 'Stop')):
                button = Button(self.fig.add_axes([0.66 + i * 0.08, 0.05, 0.07, 0.05]), name if name == 'Stop' else f'Play {name.lower()}')
                button.label.set_fontsize(8)
                button.on_clicked(lambda event, name=name: self.play(name))
                self.buttons.append(button)
            # starts low on purpose, because the hiss can be hard on the ears
            self.volume = Slider(self.fig.add_axes([0.72, 0.01, 0.18, 0.03]), 'Volume ', 0, 100, valinit=40, valfmt='%d%%')
            self.fig.text(0.66, 0.115, 'Sound warning: this plays hiss. Start low, especially with headphones.', fontsize=8, color='tab:red')
        except (ImportError, OSError):
            self.player = None
            self.fig.text(0.66, 0.07, 'To listen from here: pip install sounddevice', fontsize=9, color='gray')

        self.make_plots()
        for slider in (self.N, self.noise, self.cutoff):
            slider.on_changed(self.draw)
        self.kind.on_clicked(self.draw)
        self.fig.canvas.mpl_connect('button_release_event', self.draw_sweep)
        self.draw()
        self.draw_sweep()

    def make_plots(self):
        # the lines are made once and then only get new y values, which is a lot faster than plotting again
        for axes in (self.wave, self.freq, self.zoom, self.sweep):
            axes.grid(True, alpha=0.4)
        seconds = np.linspace(0, len(self.clean) / self.rate, len(outline(self.clean)))
        freqs, _ = average_spectrum_db(self.clean, self.rate)
        middle = int(np.argmax(np.abs(self.clean)))   # the close-up shows 7 milliseconds around the loudest moment
        self.part = slice(max(0, middle - 150), middle + 150)
        ms = np.arange(len(self.clean[self.part])) / self.rate * 1000

        # the clean signal is drawn last, so the leftover noise sticks out around it
        self.lines = {}
        for name in ('Noisy', 'Filtered', 'Clean'):
            color = self.COLORS[name]
            self.lines[name] = (self.wave.plot(seconds, seconds * 0, color=color, linewidth=0.8)[0],
                                self.freq.plot(freqs, freqs * 0, color=color, linewidth=1.3, label=name)[0],
                                self.zoom.plot(ms, ms * 0, color=color, linewidth=0.8 if name == 'Noisy' else 1.8)[0])
        self.wave.set(title='Waveform', xlabel='Time (s)', ylim=(-1, 1))
        self.freq.set(title='Spectrum', xlabel='Frequency (Hz)', ylabel='dB', ylim=(-125, -20))
        self.freq.legend(loc='upper right', fontsize=8)
        self.zoom.set(title='Close-up at the loudest moment', xlabel='Time (ms)', ylim=(-1, 1))

        self.scores_line, = self.sweep.plot(LENGTHS, LENGTHS * 0.0, color='black')
        self.best_dot, = self.sweep.plot([0], [0], 'o', color='black')
        self.now_line = self.sweep.axvline(1, color=self.COLORS['Filtered'], linestyle='--')
        self.sweep.set(title='SNR for every filter length', xlabel='Filter length N (samples)', ylabel='dB')

    def settings(self):
        return ('average' if self.kind.value_selected == 'Moving average' else 'sinc'), int(self.N.val), self.cutoff.val

    def draw(self, _=None):
        kind, N, cutoff = self.settings()
        noisy = add_noise(self.clean, self.noise.val, self.unit_noise)
        filtered = apply_filter(noisy, make_filter(kind, N, cutoff, self.rate))
        self.signals = {'Clean': self.clean, 'Noisy': noisy, 'Filtered': filtered}

        for name, (wave, freq, zoom) in self.lines.items():
            x = self.signals[name]
            wave.set_ydata(outline(x))
            freq.set_ydata(average_spectrum_db(x, self.rate)[1])
            zoom.set_ydata(x[self.part])
        self.now_line.set_xdata([N, N])
        self.fig.suptitle(f'SNR: {snr(self.clean, noisy):.1f} dB noisy, {snr(self.clean, filtered):.1f} dB filtered', fontsize=11)
        self.fig.canvas.draw_idle()

    def draw_sweep(self, _=None):
        # tries all 51 lengths, so it waits until the mouse button is let go, and is skipped if only N changed
        kind, _, cutoff = self.settings()
        key = (kind, self.noise.val, cutoff if kind == 'sinc' else None)
        if key == getattr(self, 'sweep_key', None):
            return
        self.sweep_key = key
        scores = sweep(self.clean, self.signals['Noisy'], kind, cutoff, self.rate)
        best = np.argmax(scores)
        self.scores_line.set_ydata(scores)
        self.best_dot.set_data([LENGTHS[best]], [scores[best]])
        self.best_dot.set_label(f'Best length: {LENGTHS[best]}')
        self.sweep.legend(loc='upper right', fontsize=8)
        shown = scores[np.isfinite(scores)]   # with no noise and N = 1 the score is infinite
        self.sweep.set_ylim(min(0, shown.min()) - 1, shown.max() + 2)
        self.fig.canvas.draw_idle()

    def play(self, name):
        self.player.stop()
        if name != 'Stop':
            # squared, because hearing follows loudness ratios. A new volume applies the next time Play is pressed
            self.player.play(self.signals[name] * 0.8 * (self.volume.val / 100) ** 2, self.rate)


# =============== COMMAND LINE ===============
def read_options(arguments=None):
    parser = argparse.ArgumentParser(description='Add noise to a sound, then filter it out with a low-pass filter.')
    parser.add_argument('audio', nargs='?', default=CLEAN_FILE, help=f'sound file to use ({CLEAN_FILE} if left out)')
    parser.add_argument('--demo', action='store_true', help='use a built-in tune instead of a sound file')
    parser.add_argument('--window', action='store_true', help='open a window with sliders instead of saving files')
    parser.add_argument('--length', type=int, help='filter length N in samples (5 for average, 51 for sinc if left out)')
    parser.add_argument('--noise', type=float, default=0.05, help='noise amplitude (0.05 if left out)')
    parser.add_argument('--filter', choices=('average', 'sinc'), default='average', help='moving average or windowed sinc')
    parser.add_argument('--cutoff', type=float, default=5000, help='cutoff in Hz, only used by the sinc filter (5000 if left out)')
    options = parser.parse_args(arguments)

    if options.length is None:
        options.length = 5 if options.filter == 'average' else 51
    if not 1 <= options.length <= 101:
        parser.error('--length has to be between 1 and 101')
    if options.noise < 0:
        parser.error("--noise can't be negative")
    if not options.demo and not os.path.exists(options.audio):
        parser.error(f"can't find {options.audio}. Put a recording there, name another file, or add --demo to use the built-in tune")
    return parser, options


def main():
    parser, options = read_options()
    if not options.window:
        matplotlib.use('Agg')  # 'Agg' backend saves plots to files without requiring a GUI

    signal_clean, sample_rate = demo_tune() if options.demo else load_audio(options.audio)
    if not np.any(signal_clean):
        parser.error('that sound is empty or silent')
    if not 0 < options.cutoff < sample_rate / 2:
        parser.error(f'--cutoff has to be between 0 and {sample_rate / 2:.0f} Hz, half the sample rate')
    print(f"Audio loaded: {len(signal_clean)} samples, {sample_rate} Hz sample rate")

    # random numbers with mean 0 and standard deviation of 1
    unit_noise = np.random.randn(len(signal_clean))

    if options.window:
        window = FilterWindow(signal_clean, sample_rate, unit_noise, options)
        plt.show()
        return

    signal_noisy = add_noise(signal_clean, options.noise, unit_noise)
    h = make_filter(options.filter, options.length, options.cutoff, sample_rate)
    signal_filtered = apply_filter(signal_noisy, h)

    save_results(signal_clean, signal_noisy, signal_filtered, sample_rate, options)
    print(f"SNR before filtering: {snr(signal_clean, signal_noisy):.1f} dB")
    print(f"SNR after filtering:  {snr(signal_clean, signal_filtered):.1f} dB")
    print("All processing complete!")


if __name__ == '__main__':
    main()
