.. _monte_carlo_parameters:

Monte Carlo Parameters
======================

Index
~~~~~
.. table::
    :width: 100%
    :widths: 30 70

    ============================================ ===================================================================================================================
    param_                                       Description
    ============================================ ===================================================================================================================
    :attr:`param.type`                           The type of parameter mapping.
    :attr:`param.move_range`                     The parameter move range.
    :attr:`param.func`                           The callable for performing the Monte Carlo moves.
    :attr:`param.kwargs`                         A dictionary with keyword arguments for :attr:`param.func`.
    :attr:`param.validation.allow_non_existent`  Whether to allow parameters, that are explicitly specified, for absent atoms.
    :attr:`param.validation.charge_tolerance`    Check whether the net charge of the system is integer within a given tolerance.
    :attr:`param.validation.enforce_constraints` Whether to enforce the constraints for the initial user-specified parameters.
    :attr:`param.block.param`                    The name of the forcefield parameter.
    :attr:`param.block.unit`                     The unit in which the forcefield parameters are expressed.
    :attr:`param.block.constraints`              A string or list of strings with parameter constraints.
    :attr:`param.block.guess`                    Estimate all non-specified forcefield parameters.
    :attr:`param.block.frozen`                   A sub-block with to-be frozen parameters.
    ============================================ ===================================================================================================================

.. table::
    :width: 100%
    :widths: 30 70

    =========================================== ===================================================================================================================
    psf_                                        Description
    =========================================== ===================================================================================================================
    :attr:`psf.str_file`                        The path+filename to one or more stream file.
    :attr:`psf.rtf_file`                        The path+filename to one or more MATCH-produced rtf file.
    :attr:`psf.psf_file`                        The path+filename to one or more psf files.
    :attr:`psf.ligand_atoms`                    All atoms within a ligand.
    =========================================== ===================================================================================================================

.. table::
    :width: 100%
    :widths: 30 70

    =========================================== ===================================================================================================================
    pes_                                        Description
    =========================================== ===================================================================================================================
    :attr:`pes.block.func`                      The callable for performing the Monte Carlo moves.
    :attr:`pes.block.ref`                       A list of reference values for when :attr:`~pes.block.func` operates on :class:`qmflows.Result` objects.
    :attr:`pes.block.kwargs`                    A dictionary with keyword arguments for :attr:`pes.block.func`.
    :attr:`pes.block.err_func`                  A function for computing the auxilary error of the specified PES descriptor.
    :attr:`pes.block.weight`                    A list of weights for the :attr:`~pes.block.err_func` output.
    =========================================== ===================================================================================================================

.. table::
    :width: 100%
    :widths: 30 70

    =========================================== ===================================================================================================================
    pes_validation_                             Description
    =========================================== ===================================================================================================================
    :attr:`pes_validation.block.func`           The callable for performing the Monte Carlo validation.
    :attr:`pes_validation.block.ref`            A list of reference values for when :attr:`~pes_validation.block.func` operates on :class:`qmflows.Result` objects.
    :attr:`pes_validation.block.kwargs`         A dictionary with keyword arguments for :attr:`pes_validation.block.func`.
    =========================================== ===================================================================================================================

.. table::
    :width: 100%
    :widths: 30 70

    =========================================== ===================================================================================================================
    job_                                        Description
    =========================================== ===================================================================================================================
    :attr:`job.type`                            The type of package manager.
    :attr:`job.molecule`                        One or more .xyz files with reference (QM) potential energy surfaces.
    :attr:`job.lattice`                         One or more CP2K .cell files with the lattice vectors of each mol in :attr:`job.molecule`.
    :attr:`job.block.type`                      An instance of a QMFlows :class:`~qmflows.packages.packages.Package`.
    :attr:`job.block.settings`                  The job settings as used by :class:`job.block.type`.
    :attr:`job.block.template`                  A settings template for updating :class:`job.block.settings`.
    =========================================== ===================================================================================================================

.. table::
    :width: 100%
    :widths: 30 70

    =========================================== ===================================================================================================================
    monte_carlo_                                Description
    =========================================== ===================================================================================================================
    :attr:`monte_carlo.type`                    The type of Monte Carlo procedure.
    :attr:`monte_carlo.iter_len`                The total number of ARMC iterations :math:`\kappa \omega`.
    :attr:`monte_carlo.sub_iter_len`            The length of each ARMC subiteration :math:`\omega`.
    :attr:`monte_carlo.logfile`                 The name of the ARMC logfile.
    :attr:`monte_carlo.hdf5_file`               The name of the ARMC .hdf5 file.
    :attr:`monte_carlo.path`                    The path to the ARMC working directory.
    :attr:`monte_carlo.folder`                  The name of the ARMC working directory.
    :attr:`monte_carlo.keep_files`              Which raw output files to keep: all, none, or those of crashed jobs.
    :attr:`monte_carlo.seed`                    The seed of the random number generator used for the moves.
    :attr:`monte_carlo.n_jobs`                  The number of MD jobs that may run at the same time.
    :attr:`monte_carlo.stop`                    Criteria for stopping the optimization before it runs out of iterations.
    :attr:`monte_carlo.popsize`                 The number of candidates per generation of the CMA-ES.
    :attr:`monte_carlo.sigma`                   The initial step size of the CMA-ES.
    =========================================== ===================================================================================================================

.. table::
    :width: 100%
    :widths: 30 70

    =========================================== ===================================================================================================================
    phi_                                        Description
    =========================================== ===================================================================================================================
    :attr:`phi.type`                            The type of phi updater.
    :attr:`phi.gamma`                           The constant :math:`\gamma`.
    :attr:`phi.a_target`                        The target acceptance rate :math:`\alpha_{t}`.
    :attr:`phi.phi`                             The initial value of the variable :math:`\phi`.
    :attr:`phi.func`                            The callable for updating :attr:`phi<phi.phi>`.
    :attr:`phi.kwargs`                          A dictionary with keyword arguments for :attr:`phi.func`.
    =========================================== ===================================================================================================================


.. _monte_carlo_parameters.param:

param
~~~~~
All forcefield-parameter related options.

This settings block accepts an arbitrary number of sub-blocks.

.. admonition:: Examples

    .. code:: yaml

        param:
            type: FOX.armc.ParamMapping
            move_range:
                start: 0.005
                stop: 0.1
                step: 0.005
                ratio: null
            func: numpy.multiply
            kwargs: {}
            validation:
                allow_non_existent: False
                charge_tolerance: 0.01
                enforce_constraints: False

            charge:
                param: charge
                constraints:
                    - '0.5 < Cd < 1.5'
                    - '-0.5 > Se > -1.5'
                Cd: 0.9768
                Se: -0.9768
                O_1: -0.47041
                frozen:
                    C_1: 0.4524
            lennard_jones:
                -   unit: kjmol
                    param: epsilon
                    Cd Cd: 0.3101
                    Se Se: 0.4266
                    Cd Se: 1.5225
                    frozen:
                        guess: uff
                -   unit: nm
                    param: sigma
                    Cd Cd: 0.1234
                    Se Se: 0.4852
                    Cd Se: 0.2940
                    frozen:
                        guess: uff

|

    .. attribute:: param.type

        :Parameter:     * **Type** - :class:`str` or :class:`FOX.armc.ParamMappingABC` subclass
                        * **Default Value** - ``"FOX.armc.ParamMapping"``

        The type of parameter mapping.

        Used for storing and moving user-specified forcefield values.

        .. admonition:: See Also

            :class:`FOX.armc.ParamMapping`
                A **ParamMappingABC** subclass.


    .. attribute:: param.move_range

        :Parameter:     * **Type** - array-like or :class:`dict`
                        * **Default Value** - ``{"start": 0.005, "stop": 0.1, "step": 0.005, "ratio": None}``

        The parameter move range.

        This value accepts one of the following two types of inputs:

        1. A list of allowed moves (*e.g.* :code:`[0.9, 0.95, 1.05, 1.0]`).
        2. A dictionary with the ``"start"``, ``"stop"`` and ``"step"`` keys.
            For example, the list in 1. can be reproduced with
            ``{"start": 0.05, "stop": 0.1, "step": 0.05, "ratio": None}``.

        When running the ARMC parallel procedure (:attr:`monte_carlo.type = FOX.armc.ARMCPT<monte_carlo.type>`)
        option 1. should be supplied as a nested list (*e.g.* :code:`[[0.9, 0.95, 1.05, 1.0], [0.8, 0.9, 1.1, 1.2]]`)
        and option 2. requires the additional :code:`"ratio"` keyword (*e.g.* :code:`[1, 2]`).


    .. attribute:: param.func

        :Parameter:     * **Type** - :class:`str` or :class:`Callable[[np.ndarray, np.ndarray], np.ndarray] <collections.abc.Callable>`
                        * **Default Value** - ``"numpy.multiply"``

        The callable for performing the Monte Carlo moves.

        The passed callable should be able to take two NumPy arrays as a arguments and return
        a new one.

        .. admonition:: See Also

            :func:`numpy.multiply`
                Multiply arguments element-wise.


    .. attribute:: param.kwargs

        :Parameter:     * **Type** - :class:`dict[str, object] <dict>`
                        * **Default Value** - ``{}``

        A dictionary with keyword arguments for :attr:`param.func`.


    .. attribute:: param.validation.allow_non_existent

        :Parameter:     * **Type** - :class:`bool`
                        * **Default Value** - :data:`False`

        Whether to allow parameters, that are explicitly specified, for absent atoms.

        This check is performed once, before the start of the ARMC procedure.


    .. attribute:: param.validation.charge_tolerance

        :Parameter:     * **Type** - :class:`float`
                        * **Default Value** - ``0.01``

        Check whether the net charge of the system is integer within a given tolerance.

        This check is performed once, before the start of the ARMC procedure.
        Setting this parameter to ``inf`` disables the check.


    .. attribute:: param.validation.enforce_constraints

        :Parameter:     * **Type** - :class:`bool`
                        * **Default Value** - :data:`False`

        Whether to enforce the constraints for the initial user-specified parameters.

        This option checks if the initially supplied parameters are compatible with all
        the supplied constraints; an error will be raised if this is not the case.
        Note that the constraints will always be enforced once the actual ARMC procedure
        starts.


    .. attribute:: param.block.param

        :Parameter:     * **Type** - :class:`str`

        The name of the forcefield parameter.

        .. important::

            Note that this option has no default value;
            one *must* be provided by the user.


    .. attribute:: param.block.unit

        :Parameter:     * **Type** - :class:`str`

        The unit in which the forcefield parameters are expressed.

        See the `CP2K manual <https://manual.cp2k.org/trunk/units.html>`_ for a
        comprehensive list of all available units.


    .. attribute:: param.block.constraints

        :Parameter:     * **Type** - :class:`str` or :class:`list[str] <list>`

        A string or list of strings with parameter constraints.
        Accepted types of constraints are minima/maxima (*e.g.* ``2 > Cd > 0``)
        and fixed parameter ratios (*e.g.* ``Cd == -1 * Se``).
        The special ``$LIGAND`` alias can be used for representing all
        atoms within a single ligand. For example, ``$LIGAND`` is equivalent to
        ``2 * O + C + H`` in the case of formate.


    .. attribute:: param.block.guess

        :Parameter:     * **Type** - :class:`dict[str, str] <dict>`

        Estimate all non-specified forcefield parameters.

        If specified, expects a dictionary with the ``"mode"`` key,
        *e.g.* :code:`{"mode": "uff"}` or :code:`{"mode": "rdf"}`.


    .. attribute:: param.block.frozen

        :Parameter:     * **Type** - :class:`dict`

        A sub-block with to-be frozen parameters.

        Parameters specified herein will be treated as constants rather than variables.
        Accepts forcefield parameters (*e.g.* :code:`"Cd Cd" = 1.0`) and,
        optionally, the :attr:`guess<param.block.guess>` key.


.. _monte_carlo_parameters.psf:

psf
~~~
Settings related to the construction of protein structure files (.psf).

Note that the :attr:`psf.str_file`, :attr:`psf.rtf_file` and
:attr:`psf.psf_file` options are all mutually exclusive;
only one should be specified.
Furthermore, this block is completelly optional.

.. admonition:: Examples

    .. code:: yaml

        psf:
            rtf_file: ligand.rtf
            ligand_atoms: [C, O, H]

|

    .. attribute:: psf.str_file

        :Parameter:     * **Type** - :class:`str` or :class:`list[str] <list>`
                        * **Default Value** - :data:`None`

        The path+filename to one or more stream files.

        Used for assigning atom types and charges to ligands.


    .. attribute:: psf.rtf_file

        :Parameter:     * **Type** - :class:`str` or :class:`list[str] <list>`
                        * **Default Value** - :data:`None`

        The path+filename to one or more MATCH-produced rtf files.

        Used for assigning atom types and charges to ligands.


    .. attribute:: psf.psf_file

        :Parameter:     * **Type** - :class:`str` or :class:`list[str] <list>`
                        * **Default Value** - :data:`None`

        The path+filename to one or more psf files.

        Used for assigning atom types and charges to ligands.


    .. attribute:: psf.ligand_atoms

        :Parameter:     * **Type** - :class:`str` or :class:`list[str] <list>`
                        * **Default Value** - :data:`None`

        A list with all atoms within the organic ligands.

        Used for defining residues.


.. _monte_carlo_parameters.pes:

pes
~~~
Settings to the construction of potentialy energy surface (PES) descriptors.

This settings block accepts an arbitrary number of sub-blocks,
each containg the :attr:`func<pes.block.func>` and, optionally,
:attr:`kwargs<pes.block.kwargs>` keys.

.. admonition:: Examples

    .. code:: yaml

        pes:
            rdf:
                func: FOX.MultiMolecule.init_rdf
                kwargs:
                    atom_subset: [Cd, Se, O]
            adf:
                func: FOX.MultiMolecule.init_adf
                kwargs:
                    atom_subset: [Cd, Se]
            energy:
                func: FOX.properties.get_attr  # i.e. `qmflows.Result(...).energy`
                ref: [-17.0429775897]
                kwargs:
                    name: energy
            hirshfeld_charges:
                func: FOX.properties.call_method  # i.e. `qmflows.Result(...).get_hirshfeld_charges()`
                ref:
                    - [-0.1116, 0.1930, -0.1680, -0.2606, 0.1702, 0.0598, 0.0575, 0.0598]
                kwargs:
                    name: get_hirshfeld_charges

|

    .. attribute:: pes.block.func

        :Parameter:     * **Type** - :class:`str`, :class:`Callable[[FOX.MultiMolecule], ArrayLike] <collections.abc.Callable>` or :class:`Callable[[qmflows.Result], ArrayLike] <collections.abc.Callable>`

        A callable for constructing a PES descriptor.

        The callable should return an array-like object and, as sole positional argument,
        take either a :class:`FOX.MultiMolecule` or :class:`qmflows.Results` instance.
        In the latter case one *must* supply a list of reference PES-descriptor-values to
        :attr:`pes.block.ref`.

        .. important::

            Note that this option has no default value;
            one *must* be provided by the user.

        .. admonition:: See Also

            :meth:`FOX.MultiMolecule.init_rdf`
                Initialize the calculation of radial distribution functions (RDFs).

            :meth:`FOX.MultiMolecule.init_adf`
                Initialize the calculation of angular distribution functions (ADFs).


    .. attribute:: pes.block.ref

        :Parameter:     * **Type** - :class:`list[ArrayLike] <list>` or :data:`None`
                        * **Default Value** - :data:`None`

        A list of reference values for when :attr:`~pes.block.func` operates on :class:`qmflows.Result` objects.

        If not :data:`None`, a list of :term:`numpy:array_like` objects must be supplied here,
        one equal in length to the number of supplied molecules (see :attr:`job.molecule`).


    .. attribute:: pes.block.kwargs

        :Parameter:     * **Type** - :class:`dict[str, object] <dict>`
                        * **Default Value** - ``{}``

        A dictionary with keyword arguments for :attr:`func<pes.block.func>`.


    .. attribute:: pes.block.err_func

        :Parameter:     * **Type** - :class:`str` or :class:`Callable[[ArrayLike, ArrayLike], float] <collections.abc.Callable>`
                        * **Default Value** - :func:`FOX.armc.default_error_func <FOX.armc.mse_normalized>`

        A function for computing the auxilary error of the specified PES descriptor.
        The callable should be able to take two array-like objects as arguments and return a scalar.

        .. admonition:: See Also

            :func:`FOX.armc.mse_normalized` & :func:`FOX.armc.mse_normalized_v2`
                Return a normalized mean square error (MSE) over the flattened input.

            :func:`FOX.armc.mse_normalized_weighted` & :func:`FOX.armc.mse_normalized_weighted_v2`
                Return a normalized mean square error (MSE) over the flattened subarrays of the input.

            :func:`FOX.armc.mse_normalized_max`
                Return a maximum normalized mean square error (MSE) over the flattened subarrays of the input.


    .. attribute:: pes.block.weight

        :Parameter:     * **Type** - :class:`list[float] <list>`
                        * **Default Value** - ``[1.0]``

        A list of positive weights for the :attr:`~pes.block.err_func` output.
        The list must contain exactly one entry for every molecule in :attr:`job.molecule`.


.. _monte_carlo_parameters.pes_validation:

pes_validation
~~~~~~~~~~~~~~
Settings to the construction of potentialy energy surface (PES) validators.

Functions identically w.r.t. to the pes_ block, the exception being that PES descriptors
calculated herein are do *not* affect the error;
they are only calculated for the purpose of validation.

This settings block accepts an arbitrary number of sub-blocks,
each containg the :attr:`func<pes_validation.block.func>` and, optionally,
:attr:`kwargs<pes_validation.block.kwargs>` keys.

.. admonition:: Examples

    .. code:: yaml

        pes_validation:
            adf:
                func: FOX.MultiMolecule.init_adf
                kwargs:
                    atom_subset: [Cd, Se]
                    mol_subset: !!python/object/apply:builtins.slice  # i.e. slice(None, None, 10)
                    - null
                    - null
                    - 10

|

    .. attribute:: pes_validation.block.func

        :Parameter:     * **Type** - :class:`str` or :class:`Callable[[FOX.MultiMolecule], ArrayLike] <collections.abc.Callable>`

        A callable for constructing a PES validators.

        The callable should return an array-like object and, as sole positional argument,
        take either a :class:`FOX.MultiMolecule` or :class:`qmflows.Results` instance.
        In the latter case one *must* supply a list of reference PES-descriptor-values to
        :attr:`pes_validation.block.ref`.

        The structure of this block is identintical to its counterpart in :attr:`pes.block.func`.

        .. important::

            Note that this option has no default value;
            one *must* be provided by the user.

        .. admonition:: See Also

            :meth:`FOX.MultiMolecule.init_rdf`
                Initialize the calculation of radial distribution functions (RDFs).

            :meth:`FOX.MultiMolecule.init_adf`
                Initialize the calculation of angular distribution functions (ADFs).


    .. attribute:: pes_validation.block.ref

        :Parameter:     * **Type** - :class:`list[ArrayLike] <list>` or :data:`None`
                        * **Default Value** - :data:`None`

        A list of reference values for when :attr:`~pes_validation.block.func` operates on :class:`qmflows.Result` objects.

        If not :data:`None`, a list of :term:`numpy:array_like` objects must be supplied here,
        one equal in length to the number of supplied molecules (see :attr:`job.molecule`).


    .. attribute:: pes_validation.block.kwargs

        :Parameter:     * **Type** - :class:`dict[str, object] <dict>` or :class:`list[dict[str, object]] <list>`
                        * **Default Value** - ``{}``

        A dictionary with keyword arguments for :attr:`func<pes_validation.block.func>`.

        The structure of this block is identintical to its counterpart in :attr:`pes.block.kwargs`.

        Passing a list of dictionaries allows one the use different kwargs for
        different jobs in PES-averaged ARMC or ARMCPT:

        .. code-block:: yaml

            job:
                molecule:
                    - mol_CdSeO.xyz
                    - mol_CdSeN.xyz

            pes_validation:
                rdf:
                    func: FOX.MultiMolecule.init_rdf
                    kwargs:
                        - atom_subset: [Cd, Se, O]
                        - atom_subset: [Cd, Se, N]


.. _monte_carlo_parameters.job:

job
~~~
Settings related to the running of the various molecular mechanics jobs.

In addition to having two constant keys (:attr:`~job.type` and :attr:`~job.molecule`)
this block accepts an arbitrary number of sub-blocks representing quantum and/or classical
mechanical jobs.
In the example above there are two of such sub-blocks: ``geometry_opt`` and ``md``.
The first step consists of a geometry optimization while the second one runs the
actual molecular dynamics calculation.
Note that these jobs are executed in the order as provided by the user-input.

.. admonition:: Examples

    .. code:: yaml

        job:
            type: FOX.armc.PackageManager
            molecule: .../mol.xyz

            geometry_opt:
                type: qmflows.cp2k_mm
                settings:
                    prm: .../ligand.prm
                    cell_parameters: [50, 50, 50]
                template: qmflows.templates.geometry.specific.cp2k_mm
            md:
                type: qmflows.cp2k_mm
                settings:
                    prm: .../ligand.prm
                    cell_parameters: [50, 50, 50]
                template: qmflows.templates.md.specific.cp2k_mm

|

    .. attribute:: job.type

        :Parameter:     * **Type** - :class:`str` or :class:`FOX.armc.PackageManagerABC` subclass
                        * **Default Value** - ``"FOX.armc.PackageManager"``

        The type of Auto-FOX package manager.

        Used for managing and running the actual jobs.

        .. admonition:: See Also

            :class:`FOX.armc.PackageManager`
                A **PackageManagerABC** subclass.


    .. attribute:: job.molecule

        :Parameter:     * **Type** - :class:`str` or :class:`list[str] <list>`

        One or more .xyz files with reference (QM) potential energy surfaces.


        .. important::

            Note that this option has no default value;
            one *must* be provided by the user.


    .. attribute:: job.lattice

        :Parameter:     * **Type** - :class:`str` or :class:`list[str] <list>`

        One or more CP2K .cell files with the lattice vectors of each mol in :attr:`job.molecule`.

        This option should be specified is one is performing calculations on periodic systems.


    .. attribute:: job.block.type

        :Parameter:     * **Type** - :class:`str` or :class:`qmflows.packages.Package<qmflows.packages.packages.Package>` instance
                        * **Default Value** - ``"qmflows.cp2k_mm"``

        An instance of a QMFlows Package.

        .. admonition:: See Also

            :class:`qmflows.cp2k_mm<qmflows.package.cp2k_mm.cp2m_mm>`
                An instance of :class:`~qmflows.packages.cp2k_mm.CP2KMM`.


    .. attribute:: job.block.settings

        :Parameter:     * **Type** - :class:`dict` or :class:`list[dict] <list>`
                        * **Default Value** - ``{}``

        The job settings as used by :class:`type<job.block.type>`.

        In the case of PES-averaged ARMC one can supply a list of dictionaries,
        each one representing the settings for its counterpart in :attr:`job.molecule`.

        If a :attr:`template<job.block.template>` is specified then this block
        may or may not be redundant, depending on its completeness.


    .. attribute:: job.block.template

        :Parameter:     * **Type** - :class:`dict` or :class:`str`
                        * **Default Value** - ``{}``

        A Settings template for updating :class:`settings<job.block.settings>`.

        The template can be provided either as a dictionary or, alternativelly,
        an import path pointing to a pre-existing dictionary.
        For example, :code:`"qmflows.templates.md.specific.cp2k_mm"` is equivalent to
        :code:`import qmflows; template = qmflows.templates.md.specific.cp2k_mm`.

        .. admonition:: See Also

            :class:`qmflows.templates.md<qmflows.templates.templates.md>`
                Templates for molecular dynamics (MD) calculations.

            :class:`qmflows.templates.geometry<qmflows.templates.templates.geometry>`
                Templates for geometry optimization calculations.


.. _monte_carlo_parameters.monte_carlo:

monte_carlo
~~~~~~~~~~~
Settings related to the Monte Carlo procedure itself.

.. admonition:: Examples

    .. code:: yaml

        monte_carlo:
            type: FOX.armc.ARMC
            iter_len: 50000
            sub_iter_len: 10
            logfile: armc.log
            hdf5_file: armc.hdf5
            path: .
            folder: MM_MD_workdir
            keep_files: False
            seed: 42
            n_jobs: 4
            stop:
                target_error: 0.05
                patience: 20
                max_hours: 48

|

    .. attribute:: monte_carlo.type

        :Parameter:     * **Type** - :class:`str` or :class:`FOX.armc.MonteCarloABC` subclass
                        * **Default Value** - ``"FOX.armc.ARMC"``

        The type of Monte Carlo procedure.

        .. admonition:: See Also

            :class:`FOX.armc.ARMC`
                The Addaptive Rate Monte Carlo class.

            :class:`FOX.armc.ARMCPT`
                An :class:`~FOX.armc.ARMC` subclass implementing a parallel tempering procedure.

            :class:`FOX.armc.CMAES`
                The covariance matrix adaptation evolution strategy (CMA-ES),
                see :ref:`CMA-ES optimization`.


    .. attribute:: monte_carlo.iter_len

        :Parameter:     * **Type** - :class:`int`
                        * **Default Value** - ``50000``

        The total number of ARMC iterations :math:`\kappa \omega`.


    .. attribute:: monte_carlo.sub_iter_len

        :Parameter:     * **Type** - :class:`int`
                        * **Default Value** - ``100``

        The length of each ARMC subiteration :math:`\omega`.


    .. attribute:: monte_carlo.logfile

        :Parameter:     * **Type** - :class:`str`
                        * **Default Value** - ``"armc.log"``

        The name of the ARMC logfile.


    .. attribute:: monte_carlo.hdf5_file

        :Parameter:     * **Type** - :class:`str`
                        * **Default Value** - ``"armc.hdf5"``

        The name of the ARMC .hdf5 file.


    .. attribute:: monte_carlo.path

        :Parameter:     * **Type** - :class:`str`
                        * **Default Value** - ``"."``

        The path to the ARMC working directory.


    .. attribute:: monte_carlo.folder

        :Parameter:     * **Type** - :class:`str`
                        * **Default Value** - ``"MM_MD_workdir"``

        The name of the ARMC working directory.


    .. attribute:: monte_carlo.keep_files

        :Parameter:     * **Type** - :class:`bool` or :class:`str`
                        * **Default Value** - ``True``

        Which raw output files (the folders of the MD jobs) to keep.

        * ``True``: keep all of them.
        * ``False``: delete the folder of every MD job once its results are read.
          The folder of a CP2K MD job can take 100 MB or more, so this saves a lot of disk space in long runs.
        * ``"crashed"``: as ``False``, but keep the folders of the jobs that crashed,
          so that the CP2K output of a crash can still be inspected.
          The kept folders keep their job number (*e.g.* ``md_settings.817``),
          and new jobs never reuse the name of a kept folder, also not after a restart.

        .. code-block:: yaml

            monte_carlo:
                keep_files: crashed


    .. attribute:: monte_carlo.seed

        :Parameter:     * **Type** - :class:`int`, optional
                        * **Default Value** - ``None``

        The seed of the random number generator that picks the moves:
        a non-negative integer smaller than :math:`2^{63}`.
        Two runs with the same input and seed make the same moves.

        If ``None``, a random seed is drawn.
        Either way the seed is stored in the ``"seed"`` attribute of the .hdf5 file,
        so any run can be repeated afterwards.
        The state of the random number generator is stored in the .hdf5 file as well,
        so a restarted run continues with the same moves as an uninterrupted one.


    .. attribute:: monte_carlo.n_jobs

        :Parameter:     * **Type** - :class:`int`
                        * **Default Value** - ``1``

        The number of MD jobs that may run at the same time.

        An iteration runs one job per molecule (:class:`~FOX.armc.ARMC`) or
        one job per parameter set (:class:`~FOX.armc.ARMCPT`).
        With ``n_jobs > 1`` these jobs run side by side instead of one after the other,
        each in its own directory (``md.0``, ``md.1``, ...).
        The jobs of one molecule or parameter set (*e.g.* a geometry optimization
        followed by an MD simulation) still run in order.

        For :class:`~FOX.armc.CMAES` an iteration runs one job per candidate
        (:attr:`monte_carlo.popsize`) and molecule, so ``n_jobs`` equal to
        :attr:`~monte_carlo.popsize` times the number of molecules runs a whole generation at once.

        Every job uses as many cores as its own settings ask for,
        so pick ``n_jobs`` such that ``n_jobs`` times the cores of a single job
        does not exceed the cores of the machine.


    .. attribute:: monte_carlo.stop

        :Parameter:     * **Type** - :class:`dict`, optional
                        * **Default Value** - ``{}``

        Criteria for stopping the optimization before it runs out of iterations
        (:attr:`monte_carlo.iter_len`).
        All criteria are optional and the optimization stops as soon as any of them is met;
        :attr:`monte_carlo.iter_len` remains the upper bound on the number of iterations.

        The error used by these criteria is the total error of a parameter set:
        the sum of its (weighted) errors over all PES descriptors and molecules,
        without the :math:`\phi` penalty of :eq:`3`.
        For :class:`~FOX.armc.ARMCPT` it is the lowest error among all parameter sets
        and for :class:`~FOX.armc.CMAES` the lowest error among all candidates.
        The error of the initial parameters is stored in
        the ``"initial_error"`` attribute of the .hdf5 file, a convenient reference point.

        The reason for stopping is logged and stored in the ``"stop_reason"`` attribute of
        the .hdf5 file. A restart (:code:`init_armc armc.yaml --restart`) checks
        the criteria of the new input again: with the same criteria the run stops right away,
        with looser criteria (or none) it continues where it left off.

        .. admonition:: See Also

            :class:`FOX.armc.StopCriteria`
                The criteria for stopping a Monte Carlo optimization before it runs out
                of iterations.


    .. attribute:: monte_carlo.stop.target_error

        :Parameter:     * **Type** - :class:`float`, optional
                        * **Default Value** - ``None``

        Stop once the lowest error found so far is at or below this value.

        The value is in the units of the error function (:attr:`pes.block.err_func`).
        A fraction of the error of the initial parameters, which is logged at the start of
        the run and stored in the ``"initial_error"`` attribute of the .hdf5 file,
        is a natural choice.


    .. attribute:: monte_carlo.stop.patience

        :Parameter:     * **Type** - :class:`int`, optional
                        * **Default Value** - ``None``

        Stop after this many super-iterations (:attr:`monte_carlo.sub_iter_len`)
        in a row without a new lowest error.


    .. attribute:: monte_carlo.stop.max_hours

        :Parameter:     * **Type** - :class:`float`, optional
                        * **Default Value** - ``None``

        Stop once the optimization has run for this many hours.

        The check happens after every iteration, so the run can take up to
        one iteration longer than this.
        The clock starts anew when a calculation is restarted.


    .. attribute:: monte_carlo.popsize

        :Parameter:     * **Type** - :class:`int`, optional
                        * **Default Value** - ``None``

        The number of candidates per generation (*i.e.* per iteration) of the CMA-ES,
        :math:`\lambda`.
        Only used by :attr:`monte_carlo.type = FOX.armc.CMAES<monte_carlo.type>`.

        If ``None``, :math:`4 + \lfloor 3 \ln n \rfloor` is used,
        :math:`n` being the number of parameters that the CMA-ES varies:
        the variable parameters, minus one for the net charge and
        one for every charge constraint.
        A larger population searches more broadly, at the cost of more MD jobs per generation;
        a multiple of :attr:`monte_carlo.n_jobs` makes the best use of the parallel jobs.


    .. attribute:: monte_carlo.sigma

        :Parameter:     * **Type** - :class:`float`
                        * **Default Value** - ``0.1``

        The initial step size of the CMA-ES, as a fraction of the initial parameter values.
        Only used by :attr:`monte_carlo.type = FOX.armc.CMAES<monte_carlo.type>`.

        The default of ``0.1`` draws the first candidates with parameters
        that typically differ by about 10% from their initial values.
        The CMA-ES adapts the step size (and the shape of the search distribution) itself;
        the current step size is stored in the ``"phi"`` dataset of the .hdf5 file.


.. _monte_carlo_parameters.phi:

phi
~~~
Settings related to the ARMC :math:`\phi` parameter.

.. admonition:: Examples

    .. code:: yaml

        phi:
            type: FOX.armc.PhiUpdater
            gamma: 2.0
            a_target: 0.25
            phi: 1.0
            func: numpy.add
            kwargs: {}

|

    .. attribute:: phi.type

        :Parameter:     * **Type** - :class:`str` or :class:`FOX.armc.PhiUpdaterABC` subclass
                        * **Default Value** - ``"FOX.armc.PhiUpdater"``

        The type of phi updater.

        The phi updater is used for storing, keeping track of and updating :math:`\phi`.

        .. admonition:: See Also

            :class:`FOX.armc.PhiUpdater`
                A class for applying and updating :math:`\phi`.


    .. attribute:: phi.gamma

        :Parameter:     * **Type** - :class:`float` or :class:`list[float] <list>`
                        * **Default Value** - ``2.0``

        The constant :math:`\gamma`.

        See :eq:`4`.
        Note that a list must be supplied when running the ARMC parallel
        tempering procedure (:attr:`monte_carlo.type = FOX.armc.ARMCPT<monte_carlo.type>`)


    .. attribute:: phi.a_target

        :Parameter:     * **Type** - :class:`float` or :class:`list[float] <list>`
                        * **Default Value** - ``0.25``

        The target acceptance rate :math:`\alpha_{t}`.

        See :eq:`4`.
        Note that a list must be supplied when running the ARMC parallel
        tempering procedure (:attr:`monte_carlo.type = FOX.armc.ARMCPT<monte_carlo.type>`)


    .. attribute:: phi.phi

        :Parameter:     * **Type** - :class:`float`, :class:`list[float] <list>` or ``"auto"``
                        * **Default Value** - ``1.0``

        The initial value of the variable :attr:`phi<phi.phi>`.

        See :eq:`3` and :eq:`4`.
        Note that a list must be supplied when running the ARMC parallel
        tempering procedure (:attr:`monte_carlo.type = FOX.armc.ARMCPT<monte_carlo.type>`)

        :math:`\phi` is in the units of the error, so the default of ``1.0`` can be
        far larger than the error itself, in which case nearly every move is accepted
        until :math:`\phi` has been lowered over many super-iterations.
        With ``"auto"`` the initial :math:`\phi` is set once the error of the
        initial parameters is known: 1% of that error,
        divided over the terms of the error (one per PES descriptor and molecule)
        as :math:`\phi` is added to each term.
        For :class:`~FOX.armc.ARMCPT` every parameter set starts with this same value,
        while :attr:`phi.gamma` and :attr:`phi.a_target` still differ between them.
        The value that was used is logged and stored in the .hdf5 file.


    .. attribute:: phi.func

        :Parameter:     * **Type** - :class:`str` or :class:`Callable[[float, float], float] <collections.abc.Callable>`
                        * **Default Value** - ``"numpy.add"``

        The callable for updating phi.

        The passed callable should be able to take two floats as arguments and
        return a new float.

        .. admonition:: See Also

            :func:`numpy.add`
                Add arguments element-wise.


    .. attribute:: phi.kwargs

        :Parameter:     * **Type** - :class:`dict`
                        * **Default Value** - ``{}``

        A dictionary with further keyword arguments for :attr:`phi.func`.
