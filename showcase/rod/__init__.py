"""ROD night RAW: the same HDR frame without and with RM-VAES, both into YOLO26l.

* ``settings``  paths and config
* ``export``    decode RAW, run RM-VAES, detect, write ``showcase/output/rod/manifest.json``
* ``present``   manifest → page JSON
* ``server``    FastAPI app; ``python -m showcase.rod`` serves it
"""
