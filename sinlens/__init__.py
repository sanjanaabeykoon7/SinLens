"""SinLens shared code: charset, preprocessing, CRNN model, data pipeline, decoding.

Imported by both the Colab training notebooks and the Flask app so that the
architecture and the preprocessing exist in exactly one place. A mismatch
between training and serving preprocessing is silent and shows up only as
degraded CER, so neither side is allowed its own copy.
"""

__version__ = '0.1.0'
