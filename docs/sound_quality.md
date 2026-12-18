# Sound quality Module Documentation

## Background

Sound quality (SQ) metrics are developed by acoustic engineers and researchers to provide an objective assessment of the pleasantness of a sound. Different metrics exist depending on the nature of the sound to be tested. Some of these metrics are already standardized, while some others rely on scientific articles and are still under active development. The calculation of some sound quality metrics are included in major commercial acoustic and vibration measurement and analysis software. However, some of the proposed metrics results from in-house implementation and can be dependent from one system to another. Some implementations may also lack of complete documentation and validation on publicly available standardized sound samples. Several implementations of SQ metrics in different languages can been found online, confirming the interest of the engineering and scientific community, but they often use Matlab signal processing commercial toolbox. Besides the metrics, sound quality studies requires several tool like audio signal filtering or jury testing procedure for instance.

## Overview

The module provides the following submodules:

- [roughness_daniel_weber](sound_quality/roughness_daniel_weber.md): Roughness according to Daniel and Weber methodology
- [utilities](sound_quality/utilities.md): Utility functions for sound quality metrics computation