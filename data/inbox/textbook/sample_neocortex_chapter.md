# Cortical Sequence Memory

The neocortex appears to combine local pattern detectors with longer-range context routing. In this project, local HTM-like clusters are responsible for temporal continuity, while a sparse global workspace chooses which signals deserve system-wide attention.

Timing is the first systems problem. If local modules update before the workspace stabilizes, or if replay arrives without a phase tag, the model may memorize noise instead of sequence.

An engineering-first implementation therefore treats each update as a strict tick. The system senses an input, encodes it into an SDR, predicts locally, gates globally, routes context, commits learning, and only then stores the event in replay memory.
