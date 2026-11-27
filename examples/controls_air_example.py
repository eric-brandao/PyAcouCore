import numpy as np
import matplotlib.pyplot as plt
from pyacoucore import ControlsAir, utils

#%%
# Initialize algorithm controls and air properties
controls = ControlsAir(
    temperature=20.0,
    rel_hu=50.0,
    p_atm=101325.0,
    freq_init=100.0,
    freq_end=10000.0,
    freq_step=10.0
)

controls.octave_spk(n_freq_per_band=3)
idf = utils.find_freq_index(controls.freq, freq_target=1000.0)
print("found index is {} / closest freq: {} Hz".format(idf, controls.freq[idf]))

#%%
# Calculate sound speed and air density
controls.standardized_c0_rho0()
print(f"Sound speed: {controls.c0:.2f} m/s")
print(f"Air density: {controls.rho0:.4f} kg/m³")

#%% Calculate air absorption
controls.air_absorption()
#%%
# Plot air absorption
plt.figure(figsize=(6,3))
plt.loglog(controls.freq, controls.m, '-')
plt.xlabel("Frequency [Hz]")
plt.ylabel(r"Air absorption [m$^{-1}$]")
plt.grid(True, which="both", linestyle = '--')
plt.tight_layout()
plt.show()
