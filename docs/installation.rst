
Installation
============

Requirements
------------

PyAcouCore requires Python 3.12 or later.

Development environment
-----------------------

A dedicated Conda environment can be created using:

.. code-block:: bash

    conda create -n pyacoucore-dev python=3.12 pip
    conda activate pyacoucore-dev

Development installation
------------------------

Clone the PyAcouCore repository and navigate to its root
directory.

Install the package in editable mode:

.. code-block:: bash

    python -m pip install -e ".[dev]"

Regular installation
--------------------

To install the package from a local copy of the repository:

.. code-block:: bash

    python -m pip install .

Verifying the installation
--------------------------

The installation can be verified by importing the package:

.. code-block:: python

    import pyacoucore

    print(pyacoucore.__file__)
