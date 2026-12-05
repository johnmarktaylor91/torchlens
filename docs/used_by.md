# Who uses TorchLens

This page lists courses, papers and code that use TorchLens. Each entry says what TorchLens
was used for, in the words of the project's own text or code, and links to where you can see
it. Entries were last checked on 4 December 2026. To add your own, see [Add yourself](#add-yourself).

## Courses and tutorials

- **Neuromatch Academy, NeuroAI course.** Week 1, Day 3, Tutorial 1 ("Generalization and
  representational geometry") has students "extract features from different layers of our
  networks using torchlens" with `tl.log_forward_pass`, and the course lists `torchlens` in its
  requirements. The tutorial's content creators are JohnMark Taylor (the TorchLens author) and
  Zhuofan Josh Ying.
  [Tutorial notebook](https://github.com/neuromatch/NeuroAI_Course/blob/HEAD/tutorials/W1D3_ComparingArtificialAndBiologicalNetworks/W1D3_Tutorial1.ipynb) · [requirements.txt](https://github.com/neuromatch/NeuroAI_Course/blob/HEAD/requirements.txt) ·
  [course site](https://neuroai.neuromatch.io/)
- **Deep Learning for Human Learners, a workshop by Colin Conwell.** The tutorial calls
  `tl.trace` and `tl.draw` on its ResNet example to show the residual skip connections in the
  drawn computation graph, and lists `torchlens.draw` in its table of tools for inspecting
  model internals.
  [Tutorial source](https://github.com/ColinConwell/DL4HL-Workshop/blob/HEAD/DL4HL-Tutorial.qmd) ·
  [rendered tutorial](https://colinconwell.github.io/DL4HL-Workshop/)

## Published research that used TorchLens

- **Pacheco-Estefan, Fellner, Kunz et al. (2024).** Maintenance and transformation of
  representational formats during working memory prioritization. *Nature Communications* 15,
  8234. Methods: "corNET-RT activations were extracted using TorchLens, and we corroborated
  the results using the 'TorchVision' toolbox." <https://doi.org/10.1038/s41467-024-52541-w>
- **Schubert, Saxena and Kornfeld (2024).** DeepFocus: fast focus and astigmatism correction
  for electron microscopy. *Nature Communications* 15, 948. Methods: the number of model
  parameters and the architecture visualizations in Supplementary Fig. 4 "were retrieved and
  created with" TorchLens. <https://doi.org/10.1038/s41467-024-45042-3>
- **Danner, Begemann, Elbracht et al. (2025).** Utilizing protein structure graph embeddings
  to predict the pathogenicity of missense variants. *NAR Genomics and Bioinformatics*.
  Figure 3 caption: "Schematic representation of the GCEncoder and the MPNNEncoder, created
  using torchlens." <https://doi.org/10.1093/nargab/lqaf097>
- **Moodley, Kaushik, Thambi et al. (2024).** Multi-State-Action Tokenisation in Decision
  Transformers for Multi-Discrete Action Spaces. arXiv:2407.01310. The paper describes using
  "tools like Torchlens" to "extract attention scores during evaluation" and inspect the
  attention layers of the trained models. <https://arxiv.org/abs/2407.01310>

Also cited by:
[Brain Decodes Deep Nets](https://doi.org/10.1109/cvpr52733.2024.02173) (CVPR 2024),
[Brain-like border ownership signals support prediction of natural videos](https://doi.org/10.1016/j.isci.2025.112199) (iScience, 2025),
[Face processing emerges from object-trained convolutional neural networks](https://arxiv.org/abs/2405.18800) (arXiv, 2024),
[Comgra: A Tool for Analyzing and Debugging Neural Networks](https://arxiv.org/abs/2407.21656) (arXiv, 2024) and
[Enabling Performant and Flexible Model-Internal Observability for LLM Inference](https://arxiv.org/abs/2605.11093) (arXiv, 2026).

## Research code that depends on TorchLens

- **[zche377/universal_dimensions](https://github.com/zche377/universal_dimensions)**, the
  code for Chen and Bonner (2025), Universal dimensions of visual representation, *Science
  Advances* (<https://doi.org/10.1126/sciadv.adw7697>). The figure code calls
  `tl.log_forward_pass` to find the relative depth of each model layer.
  [figures.py](https://github.com/zche377/universal_dimensions/blob/HEAD/src/lib/utils/figures.py)
- **[gylab-TAU/layer_representation_extraction_service](https://github.com/gylab-TAU/layer_representation_extraction_service)**,
  described as "A small implementation of RDM calculation from all layers of a few select
  DNNs". It calls `tl.log_forward_pass` to save the selected layers for each batch.
  [memory_efficient.py](https://github.com/gylab-TAU/layer_representation_extraction_service/blob/HEAD/rdm_calculations/memory_efficient.py)

Also declares TorchLens as a dependency:
[geometric-intelligence/neurometry](https://github.com/geometric-intelligence/neurometry/blob/HEAD/pyproject.toml).

## Tools that integrate with TorchLens

- **[Generalized Notation Notation](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation)
  (Active Inference Institute).** An optional `torchlens` extra is described as "Opt-in
  TorchLens op-level capture for the PyTorch backend", and an analysis step compares a
  specification's declared connections with the dataflow TorchLens traced.
  [pyproject.toml](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/HEAD/pyproject.toml) ·
  [analysis README](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/HEAD/src/gnn/analysis/pytorch/README.md)
- **Graphbook (Cerbrec).** A visual framework for viewing and editing deep learning models.
  In Winer, Wang, Wang and Tseng (2025), "Graphbook: An Interactive Visual Framework for
  Production-Ready Interpretable AI", the converter that turns Python and PyTorch code into
  Graphbook's tensor library "leverages the TorchLens project ... which builds a graph of
  primitive-level pytorch operations".
  [Paper (PDF)](https://drive.google.com/file/d/1JaQ3QyGZMMxvRTFVbUfy8u2abre15XZ2/view)

## Projects by the TorchLens author

[Model Menagerie](https://modelmenagerie.ai) is a catalogue of neural network diagrams drawn
with TorchLens. It is maintained by the TorchLens author and is not independent use.

## Citing TorchLens

Taylor, J., Kriegeskorte, N. Extracting and visualizing hidden activations and computational
graphs of PyTorch models with TorchLens. *Sci Rep* 13, 14375 (2023).
<https://doi.org/10.1038/s41598-023-40807-0>

## Add yourself

If you use TorchLens in a course, a paper or a project and it is missing from this page, let
me know by [contacting me](https://github.com/johnmarktaylor91/torchlens#contact) or by opening an
[issue](https://github.com/johnmarktaylor91/torchlens/issues) with a link and one line on what
you used TorchLens for. If you are listed and would like the entry changed or removed, open an
issue and it will be done.
