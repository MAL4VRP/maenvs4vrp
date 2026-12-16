.. image:: https://raw.githubusercontent.com/MAEnvs4VRP/maenvs4vrp/master/docs/source/img/readme_logo_light.png#gh-light-mode-only
   :alt: MAEnvs4VRP Logo

.. image:: https://raw.githubusercontent.com/MAEnvs4VRP/maenvs4vrp/master/docs/source/img/readme_logo_dark.png#gh-dark-mode-only
   :alt: MAEnvs4VRP Logo

MAEnvs4VRP is a library comprising multi-agent environments for simulating classic vehicle routing problems.

`Documentation <https://maenvs4vrp.readthedocs.io/en/latest/>`_ | `Install <#install>`_ | `Quickstart Notebook <https://maenvs4vrp.readthedocs.io/en/latest/content/start.html>`_ | `Train Your Model <#training>`_ | `Paper (IJOC) <https://pubsonline.informs.org/doi/10.1287/ijoc.2025.1211>`_ | `Preprint <https://arxiv.org/abs/2411.14411>`_

.. image:: https://colab.research.google.com/assets/colab-badge.svg
    :alt: Google Colab Badge
    :target: https://colab.research.google.com/github/MAEnvs4VRP/maenvs4vrp/blob/master/maenvs4vrp/learning_notebooks/1.0.0_quickstart_cvrptw.ipynb

What's NEW in v0.3.1
=====================

- **Faster step:** the environment step no longer waits for the GPU (boolean-mask indexing, ``nonzero`` and
  per-step asserts were replaced by ``torch.where``/``scatter_``), so it runs 20–35% faster on GPU and a training
  iteration of the attention model is 8–10% faster. These speed-ups leave episodes bitwise identical.
- New ``check_actions`` constructor argument (default ``True``): set it to ``False`` when the actions come from a
  masked policy to skip the per-step feasibility asserts. The training scripts do.
- ``reset(device=None)`` keeps the environment device, so an environment built with ``device="cuda"`` stays on the
  GPU; the multi-task environments now run on CUDA.
- Bug fixes, stricter solution validators and a new consistency test suite. Some results can differ from v0.3
  (PDPTW, SDVRPTW, DSVRPTW, HCVRP): see the `CHANGELOG <https://github.com/MAEnvs4VRP/maenvs4vrp/blob/master/CHANGELOG.md>`_
  and `Training performance <https://maenvs4vrp.readthedocs.io/en/latest/content/performance.html>`_.

What's NEW in v0.3!
=====================

- Added four new environments: **CVRP**, **HCVRP**, **PCVRP**, and **TOP**
- Introduced **Parallel Environments** — vectorized (batched) variants for five problems: CVRP, PCVRP, PCVRPTW, TOP, and TOPTW
- Added **Neuro Solver** baselines: Attention Model (REINFORCE, PPO, GRPO) and 2D-Ptr (REINFORCE)
- Sequential environments now support three **policy training modes** beyond agent-selection rules:

  - **Agent → Action**: agent is selected first, then an action is chosen for that agent
  - **Action → Agent**: an action is chosen first, then the agent to execute it is selected
  - **Joint (Agent, Action)**: agent and action are selected simultaneously as a pair

Environments
============

.. list-table:: Available Vehicle Routing Environments:
   :widths: 25 5 5
   :header-rows: 1

   * - Environment
     - Source
     - Docs
   * - CVRP (Capacitated Vehicle Routing Problem)
     - `Code <https://github.com/MAEnvs4VRP/maenvs4vrp/tree/master/maenvs4vrp/environments/cvrp>`__
     - `Docs <https://maenvs4vrp.readthedocs.io/en/latest/environments/cvrp/cvrp.html>`__
   * - CVRPSTW (Capacitated Vehicle Routing Problem with Soft Time Windows)
     - `Code <https://github.com/MAEnvs4VRP/maenvs4vrp/tree/master/maenvs4vrp/environments/cvrpstw>`__
     - `Docs <https://maenvs4vrp.readthedocs.io/en/latest/environments/cvrpstw/cvrpstw.html>`__
   * - CVRPTW (Capacitated Vehicle Routing Problem with Time Windows)
     - `Code <https://github.com/MAEnvs4VRP/maenvs4vrp/tree/master/maenvs4vrp/environments/cvrptw>`__
     - `Docs <https://maenvs4vrp.readthedocs.io/en/latest/environments/cvrptw/cvrptw.html>`__
   * - DSVRPTW (Dynamic Stochastic Vehicle Routing Problem with Time Windows)
     - `Code <https://github.com/MAEnvs4VRP/maenvs4vrp/tree/master/maenvs4vrp/environments/dsvrptw>`__
     - `Docs <https://maenvs4vrp.readthedocs.io/en/latest/environments/dsvrptw/dsvrptw.html>`__
   * - DVRPTW (Dynamic Vehicle Routing Problem with Time Windows)
     - `Code <https://github.com/MAEnvs4VRP/maenvs4vrp/tree/master/maenvs4vrp/environments/dvrptw>`__
     - `Docs <https://maenvs4vrp.readthedocs.io/en/latest/environments/dvrptw/dvrptw.html>`__
   * - GMTDVRP (General Multi-Tasking Depot Vehicle Routing Problems)
     - `Code <https://github.com/MAEnvs4VRP/maenvs4vrp/tree/master/maenvs4vrp/environments/gmtdvrp>`__
     - `Docs <https://maenvs4vrp.readthedocs.io/en/latest/environments/gmtdvrp/gmtdvrp.html>`__
   * - GMTVRP (General Multi-Tasking Vehicle Routing Problems)
     - `Code <https://github.com/MAEnvs4VRP/maenvs4vrp/tree/master/maenvs4vrp/environments/gmtvrp>`__
     - `Docs <https://maenvs4vrp.readthedocs.io/en/latest/environments/gmtvrp/gmtvrp.html>`__
   * - HCVRP (Heterogeneous Capacitated Vehicle Routing Problem)
     - `Code <https://github.com/MAEnvs4VRP/maenvs4vrp/tree/master/maenvs4vrp/environments/hcvrp>`__
     - `Docs <https://maenvs4vrp.readthedocs.io/en/latest/environments/hcvrp/hcvrp.html>`__
   * - MDVRPTW (Multi-Depot Vehicle Routing Problem with Time Windows)
     - `Code <https://github.com/MAEnvs4VRP/maenvs4vrp/tree/master/maenvs4vrp/environments/mdvrptw>`__
     - `Docs <https://maenvs4vrp.readthedocs.io/en/latest/environments/mdvrptw/mdvrptw.html>`__
   * - MTDVRP (Multi-Tasking Depot Vehicle Routing Problems)
     - `Code <https://github.com/MAEnvs4VRP/maenvs4vrp/tree/master/maenvs4vrp/environments/mtdvrp>`__
     - `Docs <https://maenvs4vrp.readthedocs.io/en/latest/environments/mtdvrp/mtdvrp.html>`__
   * - MTVRP (Multi-Tasking Vehicle Routing Problems)
     - `Code <https://github.com/MAEnvs4VRP/maenvs4vrp/tree/master/maenvs4vrp/environments/mtvrp>`__
     - `Docs <https://maenvs4vrp.readthedocs.io/en/latest/environments/mtvrp/mtvrp.html>`__
   * - PCVRP (Prize Collecting Vehicle Routing Problem)
     - `Code <https://github.com/MAEnvs4VRP/maenvs4vrp/tree/master/maenvs4vrp/environments/pcvrp>`__
     - `Docs <https://maenvs4vrp.readthedocs.io/en/latest/environments/pcvrp/pcvrp.html>`__
   * - PCVRPTW (Prize Collecting Vehicle Routing Problem with Time Windows)
     - `Code <https://github.com/MAEnvs4VRP/maenvs4vrp/tree/master/maenvs4vrp/environments/pcvrptw>`__
     - `Docs <https://maenvs4vrp.readthedocs.io/en/latest/environments/pcvrptw/pcvrptw.html>`__
   * - PDPTW (Pickup and Delivery Problem with Time Windows)
     - `Code <https://github.com/MAEnvs4VRP/maenvs4vrp/tree/master/maenvs4vrp/environments/pdptw>`__
     - `Docs <https://maenvs4vrp.readthedocs.io/en/latest/environments/pdptw/pdptw.html>`__
   * - SDVRPTW (Split Delivery Vehicle Routing Problem with Time Windows)
     - `Code <https://github.com/MAEnvs4VRP/maenvs4vrp/tree/master/maenvs4vrp/environments/sdvrptw>`__
     - `Docs <https://maenvs4vrp.readthedocs.io/en/latest/environments/sdvrptw/sdvrptw.html>`__
   * - TOP (Team Orienteering Problem)
     - `Code <https://github.com/MAEnvs4VRP/maenvs4vrp/tree/master/maenvs4vrp/environments/top>`__
     - `Docs <https://maenvs4vrp.readthedocs.io/en/latest/environments/top/top.html>`__
   * - TOPTW (Team Orienteering Problem with Time Windows)
     - `Code <https://github.com/MAEnvs4VRP/maenvs4vrp/tree/master/maenvs4vrp/environments/toptw>`__
     - `Docs <https://maenvs4vrp.readthedocs.io/en/latest/environments/toptw/toptw.html>`__

Parallel Environments
=====================

Vectorized (batched) environments that process multiple problem instances simultaneously, enabling faster training through parallelism.

.. list-table:: Available Parallel Environments:
   :widths: 25 5 5
   :header-rows: 1

   * - Environment
     - Source
     - Docs
   * - CVRP (Capacitated Vehicle Routing Problem)
     - `Code <https://github.com/MAEnvs4VRP/maenvs4vrp/tree/master/maenvs4vrp/parallel_environments/cvrp>`__
     - `Docs <https://maenvs4vrp.readthedocs.io/en/latest/parallel_environments/cvrp/cvrp.html>`__
   * - PCVRP (Prize Collecting Vehicle Routing Problem)
     - `Code <https://github.com/MAEnvs4VRP/maenvs4vrp/tree/master/maenvs4vrp/parallel_environments/pcvrp>`__
     - `Docs <https://maenvs4vrp.readthedocs.io/en/latest/parallel_environments/pcvrp/pcvrp.html>`__
   * - PCVRPTW (Prize Collecting Vehicle Routing Problem with Time Windows)
     - `Code <https://github.com/MAEnvs4VRP/maenvs4vrp/tree/master/maenvs4vrp/parallel_environments/pcvrptw>`__
     - `Docs <https://maenvs4vrp.readthedocs.io/en/latest/parallel_environments/pcvrptw/pcvrptw.html>`__
   * - TOP (Team Orienteering Problem)
     - `Code <https://github.com/MAEnvs4VRP/maenvs4vrp/tree/master/maenvs4vrp/parallel_environments/top>`__
     - `Docs <https://maenvs4vrp.readthedocs.io/en/latest/parallel_environments/top/top.html>`__
   * - TOPTW (Team Orienteering Problem with Time Windows)
     - `Code <https://github.com/MAEnvs4VRP/maenvs4vrp/tree/master/maenvs4vrp/parallel_environments/toptw>`__
     - `Docs <https://maenvs4vrp.readthedocs.io/en/latest/parallel_environments/toptw/toptw.html>`__

Neuro Solvers
=============

Built-in neural network baselines ready to train on any parallel environment.

.. list-table:: Available Neuro Solvers:
   :widths: 25 5 5
   :header-rows: 1

   * - Solver
     - Source
     - Docs
   * - Attention Model (REINFORCE / PPO / GRPO)
     - `Code <https://github.com/MAEnvs4VRP/maenvs4vrp/tree/master/maenvs4vrp/neuro_solvers/attention_model>`__
     - `Docs <https://maenvs4vrp.readthedocs.io/en/latest/neuro_solvers/attention_model/attention_model.html>`__
   * - 2D-Ptr (REINFORCE)
     - `Code <https://github.com/MAEnvs4VRP/maenvs4vrp/tree/master/maenvs4vrp/neuro_solvers/two_d_ptr>`__
     - `Docs <https://maenvs4vrp.readthedocs.io/en/latest/neuro_solvers/two_d_ptr/two_d_ptr.html>`__

Install
==========

Prerequisites
-------------

The library requires Python 3.11 or higher for installation, and it has been tested and confirmed stable with Python 3.13.5.

We use `uv <https://docs.astral.sh/uv/>`_ for fast, reliable dependency management. If you're familiar with ``pip`` and ``virtualenv``, ``uv`` works similarly but is much faster and handles environment creation automatically.

Install uv:

.. code:: shell

    # macOS with Homebrew
    brew install uv

    # macOS and Linux (official installer)
    curl -LsSf https://astral.sh/uv/install.sh | sh

    # Windows
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

    # Or with pip/pipx
    pip install uv

Installation
------------

The easiest way to install MAEnvs4VRP is directly from PyPI:

.. code:: shell

    pip install maenvs4vrp

**Development installation** (to also run notebooks, training scripts, and tests):

Clone the repository and install with ``uv``:

.. code:: shell

    git clone https://github.com/MAEnvs4VRP/maenvs4vrp.git && cd maenvs4vrp
    uv sync

``uv sync`` automatically:

- Creates a virtual environment in ``.venv/``
- Installs Python 3.13.5 (if needed)
- Installs all dependencies from ``pyproject.toml``
- Creates a ``uv.lock`` file for reproducible builds

.. note::
   The ``uv.lock`` file pins exact dependency versions for reproducibility.
   It's committed to the repository to ensure consistent environments across
   development and CI, but doesn't affect users who install the package via pip.

To run commands in this environment, use ``uv run``:

.. code:: shell

    uv run python your_script.py
    uv run pytest

Or activate the environment traditionally if you prefer:

.. code:: shell

    source .venv/bin/activate  # On Windows: .venv\Scripts\activate
    python your_script.py


For more details, see the `uv documentation <https://docs.astral.sh/uv/>`_.

Getting Started
===================

We've prepared five hands-on notebooks that walk you through the library's different functionalities and environments. Feel free to explore them and use them as a starting point for your own experiments.

.. list-table::
   :widths: 20 30 50
   :header-rows: 1

   * - Notebook
     - Description
     - Colab
   * - `01: Quickstart <https://maenvs4vrp.readthedocs.io/en/latest/notebooks/1.0.0_quickstart_cvrptw.html>`_
     - Learning MAEnvs4VRP basic usage.
     - |colab-quickstart|
   * - `02: MAEnvs4VRP library <https://maenvs4vrp.readthedocs.io/en/latest/notebooks/2.0.0_maenvs4vrp_exploration_and_challenges.html>`_
     - Exploring MAEnvs4VRP library with challenges.
     - |colab-challenges|
   * - `03: Multi-Tasking Environments <https://maenvs4vrp.readthedocs.io/en/latest/notebooks/3.0.0_multitask_environments.html>`_
     - Exploring MAEnvs4VRP multi-tasking environments.
     - |colab-multitask|
   * - `04: Stochastic Environments <https://maenvs4vrp.readthedocs.io/en/latest/notebooks/4.0.0_maenvs4vrp_stochastic_environments.html>`_
     - Adapting MAEnvs4VRP deterministic environments into stochastic ones.
     - |colab-stochastic|
   * - `05: PyVRP <https://maenvs4vrp.readthedocs.io/en/latest/notebooks/5.0.0_PyVRP_cvrptw_solver.html>`_
     - Exploring PyVRP on MAEnvs4VRP instances and environments.
     - |colab-PyVRP|

.. |colab-quickstart| image:: https://colab.research.google.com/assets/colab-badge.svg
   :alt: Google Colab Badge
   :target: https://colab.research.google.com/github/MAEnvs4VRP/maenvs4vrp/blob/master/maenvs4vrp/learning_notebooks/1.0.0_quickstart_cvrptw.ipynb
.. |colab-challenges| image:: https://colab.research.google.com/assets/colab-badge.svg
   :alt: Google Colab Badge
   :target: https://colab.research.google.com/github/MAEnvs4VRP/maenvs4vrp/blob/master/maenvs4vrp/learning_notebooks/2.0.0_maenvs4vrp_exploration_and_challenges.ipynb
.. |colab-multitask| image:: https://colab.research.google.com/assets/colab-badge.svg
   :alt: Google Colab Badge
   :target: https://colab.research.google.com/github/MAEnvs4VRP/maenvs4vrp/blob/master/maenvs4vrp/learning_notebooks/3.0.0_multitask_environments.ipynb
.. |colab-stochastic| image:: https://colab.research.google.com/assets/colab-badge.svg
   :alt: Google Colab Badge
   :target: https://colab.research.google.com/github/MAEnvs4VRP/maenvs4vrp/blob/master/maenvs4vrp/learning_notebooks/4.0.0_maenvs4vrp_stochastic_environments.ipynb
.. |colab-PyVRP| image:: https://colab.research.google.com/assets/colab-badge.svg
   :alt: Google Colab Badge
   :target: https://colab.research.google.com/github/MAEnvs4VRP/maenvs4vrp/blob/master/maenvs4vrp/learning_notebooks/5.0.0_PyVRP_cvrptw_solver.ipynb

Training
=============

The built-in neuro solver baselines can be trained directly on any sequential environment. For example:

**Attention Model — REINFORCE with shared baseline:**

.. code-block:: bash

    uv run python maenvs4vrp/neuro_solvers/attention_model/train_reinforce_shared_baseline.py \
        --vrp_env toptw --num_agents 5 --num_nodes 51 --selection stime

**Attention Model — PPO:**

.. code-block:: bash

    uv run python maenvs4vrp/neuro_solvers/attention_model/train_ppo.py \
        --vrp_env toptw --num_agents 5 --num_nodes 51 --selection stime

When you write your own training loop, build the environment on the device of the policy and skip the per-step
action checks, since a masked policy only picks feasible actions:

.. code-block:: python

    env = Environment(instance_generator_object=gen, obs_builder_object=obs,
                      agent_selector_object=sel, reward_evaluator=rew,
                      device="cuda", check_actions=False)

Request the static node features (``nodes_static``) only at reset, not at every step.
See `Training performance <https://maenvs4vrp.readthedocs.io/en/latest/content/performance.html>`_ for details.

Unit Testing
=================

Unit tests are located in the `/tests/unit/` directory.

First, ensure you have the development dependencies installed:

.. code-block:: bash

    uv sync --extra dev

Then you can run individual tests as follows:

.. code-block:: bash

    uv run pytest tests/unit/test_environment_setup.py

.. code-block:: bash

    uv run pytest tests/unit/environments/seed_test.py

To run the full unit test suite and verify compatibility across different environments with customizable parameters, use:

.. code-block:: bash

    uv run pytest --device cpu --batch 1 --num_agents 2 --num_nodes 11

``tests/unit/test_golden_rollouts.py`` replays stored random episodes of every environment and checks that
actions, rewards and final states are unchanged; run it after any change to an environment step.

For additional details and examples, please refer to the documentation.


Directory Tree Structure
===========================

.. code:: text

    ├───maenvs4vrp
    │   ├───core
    │   ├───environments
    │   │   ├───cvrp
    │   │   ├───cvrpstw
    │   │   ├───cvrptw
    │   │   ├───dsvrptw
    │   │   ├───dvrptw
    │   │   ├───gmtdvrp
    │   │   ├───gmtvrp
    │   │   ├───hcvrp
    │   │   ├───mdvrptw
    │   │   ├───mtdvrp
    │   │   ├───mtvrp
    │   │   ├───pcvrp
    │   │   ├───pcvrptw
    │   │   ├───pdptw
    │   │   ├───sdvrptw
    │   │   ├───top
    │   │   ├───toptw
    │   ├───neuro_solvers
    │   │   ├───attention_model
    │   │   ├───two_d_ptr
    │   ├───parallel_environments
    │   │   ├───cvrp
    │   │   ├───pcvrp
    │   │   ├───pcvrptw
    │   │   ├───top
    │   │   ├───toptw
    │   ├───learning_notebooks
    │   ├───utils
    ├───tests
    │   ├───unit
    │   │   ├───environments

Citation
===============

To credit the library in your publications, use this citation:

.. code-block:: bibtex

    @article{gama2026maenvs4vrp,
      title={Multiagent Environments for Vehicle Routing Problems},
      author={Ricardo Gama and Ricardo Cunha and Daniel Fuertes and Carlos R. del-Blanco and Hugo L. Fernandes},
      year={2026},
      journal={INFORMS Journal on Computing},
      doi={10.1287/ijoc.2025.1211},
      url={https://pubsonline.informs.org/doi/10.1287/ijoc.2025.1211},
      note={\url{https://github.com/MAEnvs4VRP/maenvs4vrp}}
    }

Contributing
============
We welcome contributions to **MAEnvs4VRP**!
If you'd like to use this library in your academic research/industry projects, or if you have suggestions, feature requests, or any feedback, we'd be happy to hear from you.

Feel free to `open an issue <https://github.com/MAEnvs4VRP/maenvs4vrp/issues>`_ or submit a `pull request <https://github.com/MAEnvs4VRP/maenvs4vrp/pulls>`_. If you would like to contribute, please follow the project conventions described in `AGENTS.md <https://github.com/MAEnvs4VRP/maenvs4vrp/blob/master/AGENTS.md>`_. We welcome and look forward to all contributions to MAEnvs4vrp


Acknowledgements
=================
MAEnvs4VRP has been inspired by, and benefits from, the ideas and tooling of the broader open-source community. In particular, we would like to thank `PettingZoo <https://pettingzoo.farama.org/>`_,
`Flatland <https://github.com/flatland-association/flatland-rl/>`_, `MARDAM <https://gitlab.inria.fr/gbono/mardam>`_, `RL4CO <https://rl4co.readthedocs.io/en/latest//>`_, `RoutFinder <https://github.com/ai4co/routefinder/tree/main//>`_, `PyVRP <https://pyvrp.org//>`_ .
