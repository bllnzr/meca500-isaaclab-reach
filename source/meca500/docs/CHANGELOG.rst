Changelog
---------

0.1.0 (2025-10-26)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Created an initial template for building an extension or project based on Isaac Lab

0.2.0 (2026-12-07)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Meca500 reaching task ``Isaac-Reach-Meca500-Direct-v0`` (alias ``Template-Meca500-Direct-v0``).
* ``meca500.robots.meca500.MECA500_CFG`` so the project no longer depends on a modified Isaac Lab checkout.

Changed
^^^^^^^

* Flattened the project to the standard Isaac Lab external-project layout; run scripts with ``python scripts/...``.
* Log directories renamed from ``cartpole_direct`` to ``meca500_reach``.
