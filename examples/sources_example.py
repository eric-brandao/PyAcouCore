import numpy as np
from pyacoucore import Source

#%% Single source 
source = Source()
print("Single source: \n ")
print(source.coord)
print(source.coord_sph)
print(source.q)
print(source.ns)

#%% Single source spherical coordinate 
source = Source(coord_sph = [1, np.pi/2, 0])
print("Single source spherical coordinate: \n ")
print(source.coord)
print(source.coord_sph)
print(source.q)
print(source.ns)

#%% Multiple sources with identical volume velocities
source = Source(
    coord_cart=[
        [-0.5, 0.0, 1.0],
        [ 0.0, 0.0, 1.0],
        [ 0.5, 0.0, 1.0]
    ],
    q=0.01
)

print("Multiple sources with identical volume velocities: \n ")
print(source.coord)
print(source.coord_sph)
print(source.q)
print(source.ns)

#%% Two sources with different phases
source = Source(
    coord_cart=[
        [-0.1, 0.0, 1.0],
        [ 0.1, 0.0, 1.0]
    ],
    q=[1.0, -1.0]
)

print("Two sources with different phases: \n ")
print(source.coord)
print(source.coord_sph)
print(source.q)
print(source.ns)