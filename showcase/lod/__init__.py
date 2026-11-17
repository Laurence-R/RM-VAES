"""LOD test-set comparison: Baseline vs SCI++ vs RM-VAES (L-R).

* ``settings``  paths, labels, config
* ``pairing``   match ``ldr-dark`` with ``raw-dark``
* ``sci_pp``    SCI++ wrapper over ``third_party/SCI``
* ``export``    run all three flows, write ``showcase/output/lod/manifest.json``
* ``present``   manifest → page JSON
* ``server``    FastAPI app; ``python -m showcase.lod`` serves it
"""
