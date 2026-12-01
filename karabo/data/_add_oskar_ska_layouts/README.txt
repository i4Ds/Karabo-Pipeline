Setup:
- Create and activate a Python 3.12 virtual env / conda env / similar (tested with Python 3.12 and ska-ost-array-config 3.2.0)
- pip install ska-ost-array-config --extra-index-url https://artefact.skao.int/repository/pypi-internal/simple

array_config_to_karabo_json.py (SKA-Mid AA0.5, AA1, AA2, AA*, AA4 and SKA-Low AA0.5, AA1, AA*, AA4 telescope JSONs with SEFDs):
- Tested with Python 3.12, ska-ost-array-config 3.2.0 and ska-ost-senscalc 12.0.1
- pip install ska-ost-array-config==3.2.0 ska-ost-senscalc==12.0.1 --extra-index-url https://artefact.skao.int/repository/pypi-internal/simple
- Run from karabo/data: python _add_oskar_ska_layouts/array_config_to_karabo_json.py
- ska-ost-array-config 3.2.0 reproduces the positions of the SKA-MID-*.ska-ost-array-config-2.3.1.tm and SKA-LOW-*.ska-ost-array-config-2.3.1.tm layouts exactly; version 2.3.1 is no longer available on the package index.
- Exception: SKA-Low AA2 has 68 stations in 3.2.0 instead of 64, so it is not converted.
- Later versions (e.g. 5.0.0) change the dish selection and order.
