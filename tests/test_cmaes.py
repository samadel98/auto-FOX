"""Tests for :class:`FOX.armc.CMAES`."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Generator, Iterable, Mapping, Optional, Sequence, Tuple

import h5py
import numpy as np
import pandas as pd
import pytest
import yaml
from assertionlib import assertion

from FOX import from_hdf5, MultiMolecule
from FOX._nanoutils import UniqueLoader
from FOX.armc import dict_to_armc, run_armc, CMAES
from FOX.armc.mc_post_process import AtomsFromPSF
from FOX.entry_points import main_armc_report
from FOX.recipes import get_best
from FOX.testing_utils import load_results
from FOXdata import ARMCPT_DIR as ARMCPT_REF

PATH = Path('tests') / 'test_files'


def _get_cmaes(
    path: Path, folder: str, seed: int = 1, *, n_results: int = 6, **mc_kwargs: Any,
) -> Tuple[CMAES, Dict[str, Any]]:
    """Construct a short CMA-ES run with 3 candidates per generation.

    The MD jobs are replaced by the (unrelated) results of an ARMC-PT run with 3 parameter sets,
    skipping its first iteration as all three of its parameter sets are identical there.

    """
    with open(PATH / 'armc_ref.yaml', 'r') as f:
        dct = yaml.load(f.read(), Loader=UniqueLoader)
    dct['monte_carlo'].update(
        type='FOX.armc.CMAES', popsize=3, iter_len=6, sub_iter_len=2,
        path=str(path), folder=folder, seed=seed,
    )
    dct['monte_carlo'].update(mc_kwargs)
    armc, job_kwargs = dict_to_armc(dct)
    assert isinstance(armc, CMAES)
    armc.package_manager.hook = iter(load_results(ARMCPT_REF, n=3)[1:1 + n_results])
    return armc, job_kwargs


def _get_cmaes_multi(
    path: Path, folder: str, seed: int = 1, *, n_mol: int = 2, n_results: int = 4,
    **mc_kwargs: Any,
) -> Tuple[CMAES, Dict[str, Any]]:
    """Construct a short state-averaged CMA-ES run with 3 candidates per generation.

    The **n_mol** molecules are copies of the same system, with frozen charges and
    a PES weight of ``m + 1`` for molecule ``m``.
    Every molecule of a candidate gets the same (unrelated) MD results of an ARMC-PT run,
    so the errors of molecule ``m`` are those of molecule 0 times ``m + 1``.

    """
    with open(PATH / 'armc_ref.yaml', 'r') as f:
        dct = yaml.load(f.read(), Loader=UniqueLoader)
    dct['job']['molecule'] = n_mol * [dct['job']['molecule']]
    dct['psf']['str_file'] = n_mol * [dct['psf']['str_file']]
    charge = dct['param']['charge']
    dct['param']['charge'] = {
        'param': 'charge',
        'frozen': {k: v for k, v in charge.items() if k not in {'param', 'constraints'}},
    }
    dct['pes']['rdf']['weight'] = [float(m + 1) for m in range(n_mol)]
    dct['monte_carlo'].update(
        type='FOX.armc.CMAES', popsize=3, iter_len=4, sub_iter_len=2,
        path=str(path), folder=folder, seed=seed,
    )
    dct['monte_carlo'].update(mc_kwargs)
    armc, job_kwargs = dict_to_armc(dct)
    assert isinstance(armc, CMAES)
    results = load_results(ARMCPT_REF, n=3)[1:1 + n_results]
    armc.package_manager.hook = iter([n_mol * r for r in results])
    return armc, job_kwargs


class _Interrupt(Exception):
    """Raised by :func:`_interrupt_after` to simulate an interrupted calculation."""


def _interrupt_after(iterable: Iterable[Any], n: int) -> Generator[Any, None, None]:
    """Yield the first **n** items of **iterable**, then raise :exc:`_Interrupt`."""
    iterator = iter(iterable)
    for _ in range(n):
        yield next(iterator)
    raise _Interrupt


def _crash(
    hook: Iterable[Tuple[Any, ...]], crashed: Mapping[int, Sequence[int]],
) -> Generator[Tuple[Any, ...], None, None]:
    """Yield the results of **hook**, with the jobs ``crashed[i]`` of the ``i``-th item crashed."""
    for i, results in enumerate(hook):
        idx = crashed.get(i, ())
        yield tuple(
            SimpleNamespace(status='crashed') if j in idx else result
            for j, result in enumerate(results)
        )


def _charges(armc: CMAES, param: np.ndarray) -> pd.Series:
    """Return the charges of the parameters **param**, ordered as ``armc.param.param``."""
    is_charge = armc.param.param.index.get_level_values(1) == 'charge'
    index = armc.param.param.index[is_charge].get_level_values(2)
    return pd.Series(param[is_charge], index=index)


def _net_charge(armc: CMAES, param: np.ndarray) -> float:
    """Return the net charge of the parameters **param**, ordered as ``armc.param.param``."""
    count = armc.param.metadata.loc[('charge', 'charge'), (0, 'count')].astype(np.float64)
    return float((_charges(armc, param) * count).sum())


def _ligand_charge(armc: CMAES, param: np.ndarray) -> float:
    """Return the charge of the ligand in the constraint ``Cd == -2 * $LIGAND``."""
    _, ligand = armc.param.constraints['charge', 'charge']
    return float((_charges(armc, param)[ligand.index] * ligand).sum())


def test_cmaes(tmp_path: Path) -> None:
    """Test a short CMA-ES run."""
    armc, job_kwargs = _get_cmaes(tmp_path, 'run')
    param0 = armc.param.param[0].values.copy()
    run_armc(armc, restart=False, **job_kwargs)
    assertion.assert_(next, armc.package_manager.hook, exception=StopIteration)
    assertion.eq(armc.n_candidates, 3)
    assertion.is_(armc.stop_reason, None)

    with h5py.File(tmp_path / 'run' / 'armc.hdf5', 'r') as f:
        param = f['param'][:].reshape(-1, 3, len(param0))
        aux_error = f['aux_error'][:].reshape(-1, 3)
        acceptance = f['acceptance'][:].reshape(-1, 3)
        phi = f['phi'][:]
        initial_error = f.attrs['initial_error']
        assertion.gt(f['cmaes_state'].size, 0)

    # The first candidate holds the initial parameters, with their charges moved
    # by < 1e-5 to satisfy `Cd == -2 * $LIGAND` and the (integer) net charge exactly
    np.testing.assert_allclose(param[0, 0], param0, rtol=1e-4)
    assertion.isclose(initial_error, aux_error[0, 0])

    # Every generation selects the best candidate (mu = 1 for 3 candidates)
    np.testing.assert_array_equal(acceptance.sum(axis=1), 1)
    np.testing.assert_array_equal(acceptance.argmax(axis=1), aux_error.argmin(axis=1))
    assertion.assert_(np.all, (phi > 0) & (phi < 0.1))

    # Frozen parameters stay put, bounds and the net charge are respected
    frozen = armc.param.metadata[0, 'frozen'].values.astype(bool)
    np.testing.assert_array_equal(
        param[..., frozen], np.broadcast_to(param0[frozen], param[..., frozen].shape)
    )
    prm_min = armc.param.metadata[0, 'min'].values.astype(np.float64)
    prm_max = armc.param.metadata[0, 'max'].values.astype(np.float64)
    assertion.assert_(np.all, (prm_min <= param) & (param <= prm_max))
    assertion.eq(armc.param._net_charge[0], 0)
    for p in param.reshape(-1, len(param0)):
        assertion.isclose(_net_charge(armc, p), 0, abs_tol=1e-8)
        assertion.isclose(_charges(armc, p)['Cd'], _ligand_charge(armc, p), abs_tol=1e-8)


def test_cmaes_seed(tmp_path: Path) -> None:
    """Test that CMA-ES runs with the same seed draw the same candidates."""
    params = []
    for folder, seed in [('run1', 1), ('run2', 1), ('run3', 2)]:
        armc, job_kwargs = _get_cmaes(tmp_path, folder, seed)
        run_armc(armc, restart=False, **job_kwargs)
        with h5py.File(tmp_path / folder / 'armc.hdf5', 'r') as f:
            params.append(f['param'][:])
    np.testing.assert_array_equal(params[0], params[1])
    assertion.assert_(np.array_equal, params[0], params[2], invert=True)


@pytest.mark.parametrize('n_results', [1, 3, 4])
def test_cmaes_restart(n_results: int, tmp_path: Path) -> None:
    """Test that a restarted CMA-ES run draws the same candidates as an uninterrupted one."""
    armc1, job_kwargs1 = _get_cmaes(tmp_path, 'ref')
    run_armc(armc1, restart=False, **job_kwargs1)

    armc2, job_kwargs2 = _get_cmaes(tmp_path, 'restart')
    armc2.package_manager.hook = _interrupt_after(armc2.package_manager.hook, n_results)
    with pytest.raises(_Interrupt):
        run_armc(armc2, restart=False, **job_kwargs2)

    # A different seed: the restart continues from the state stored in the .hdf5 file
    armc3, job_kwargs3 = _get_cmaes(tmp_path, 'restart', seed=2)
    armc3.package_manager.hook = iter(load_results(ARMCPT_REF, n=3)[1 + n_results:7])
    run_armc(armc3, restart=True, **job_kwargs3)
    assertion.assert_(next, armc3.package_manager.hook, exception=StopIteration)

    with h5py.File(tmp_path / 'ref' / 'armc.hdf5', 'r') as f1, \
            h5py.File(tmp_path / 'restart' / 'armc.hdf5', 'r') as f2:
        for key in ('param', 'acceptance', 'phi', 'aux_error'):
            np.testing.assert_array_equal(f1[key][:], f2[key][:], err_msg=key)
        assertion.eq(f1.attrs['initial_error'], f2.attrs['initial_error'])


def test_cmaes_to_param(tmp_path: Path) -> None:
    """Test that the parameters of a candidate do not depend on the memory layout of the map.

    The map is C-ordered after a restart (read from the .hdf5 file),
    while the matrix product of BLAS can differ in the last bit between memory layouts.

    """
    armc, _ = _get_cmaes(tmp_path, 'run')
    armc._offset, transform, x0 = armc._get_transform()
    rng = np.random.default_rng(0)
    for x in x0 + 0.1 * rng.standard_normal((100, len(x0))):
        armc._transform = np.asfortranarray(transform)
        p_f = armc._to_param(x)
        armc._transform = np.ascontiguousarray(transform)
        np.testing.assert_array_equal(armc._to_param(x), p_f)
        np.testing.assert_allclose(p_f, armc._offset + transform @ x, rtol=0, atol=1e-14)


def _use_quadratic_error(armc: CMAES, factor: np.ndarray) -> None:
    """Replace the MD jobs and PES descriptors of **armc** by a quadratic function.

    The minimum lies at the initial parameters times **factor**, except for the
    Se and OG2D2 charges, which follow from the net charge and ``Cd == -2 * $LIGAND``.

    """
    idx = armc._variable_index()
    p0 = armc.param.param.loc[idx, 0].values.astype(np.float64)
    target = p0 * factor

    is_charge = idx.get_level_values(1) == 'charge'
    if is_charge.any():
        q = _charges(armc, armc.param.param[0].values.astype(np.float64))
        q_var = pd.Series(target[is_charge], index=idx[is_charge].get_level_values(2))
        q[q_var.index] = q_var
        count = armc.param.metadata.loc[('charge', 'charge'), (0, 'count')].astype(np.float64)
        q['OG2D2'] = (-q['Cd'] - 2 * q['CG2O3'] - 2 * q['HGR52']) / 4
        q['Se'] = 0.0
        q['Se'] = -(q * count).sum() / count['Se']
        target[is_charge] = q[q_var.index].values

    def err_func(ref: np.ndarray, value: np.ndarray) -> float:
        return float(np.sum((value - ref)**2))

    armc.pes = {'x.0': SimpleNamespace(ref=np.zeros(len(idx)), err_func=err_func, weight=1.0)}
    armc.pes_validation = {}

    def get_pes_descriptors(
        get_first_key: bool = False,
    ) -> Tuple[Dict[str, Any], Dict[str, Any], None]:
        param = armc.param.param.loc[idx]
        ret = {f'x.{i}': (param[i].values - target) / np.abs(p0) for i in param.columns}
        return ret, {}, None

    armc.get_pes_descriptors = get_pes_descriptors  # type: ignore[method-assign]


@pytest.mark.parametrize('stop', [None, {'target_error': 1e-3}], ids=['iter_len', 'target_error'])
def test_cmaes_converges(stop: Optional[Dict[str, Any]], tmp_path: Path) -> None:
    """Test that the CMA-ES finds the minimum of a quadratic function."""
    armc, job_kwargs = _get_cmaes(tmp_path, 'run', popsize=8, iter_len=100, sub_iter_len=10,
                                  stop=stop)
    rng = np.random.default_rng(0)
    _use_quadratic_error(armc, rng.uniform(0.85, 1.15, size=len(armc._variable_index())))
    run_armc(armc, restart=False, **job_kwargs)

    with h5py.File(tmp_path / 'run' / 'armc.hdf5', 'r') as f:
        initial_error = f.attrs['initial_error']
        error = f['aux_error'][:].reshape(-1, 8)
    best_error = np.nanmin(error)
    if stop is None:
        assertion.is_(armc.stop_reason, None)
        assertion.lt(best_error, 1e-4 * initial_error)
    else:
        assertion.contains(armc.stop_reason, 'target_error')
        assertion.le(best_error, 1e-3)
        assertion.lt(np.isfinite(error).sum(), 8 * 100)


@pytest.mark.parametrize('dct,exc', [
    ({'type': 'FOX.armc.ARMC', 'popsize': 4}, ValueError),
    ({'type': 'FOX.armc.ARMC', 'sigma': 0.1}, ValueError),
    ({'popsize': 1}, Exception),
    ({'popsize': True}, Exception),
    ({'sigma': 0}, Exception),
], ids=['armc_popsize', 'armc_sigma', 'popsize_1', 'popsize_bool', 'sigma_0'])
def test_cmaes_input_raise(dct: Dict[str, Any], exc: type, tmp_path: Path) -> None:
    """Test that invalid CMA-ES options are rejected."""
    with open(PATH / 'armc_ref.yaml', 'r') as f:
        inp = yaml.load(f.read(), Loader=UniqueLoader)
    inp['monte_carlo'].update(type='FOX.armc.CMAES', path=str(tmp_path))
    inp['monte_carlo'].update(dct)
    with pytest.raises(exc):
        dict_to_armc(inp)


def test_cmaes_phi_raise(tmp_path: Path) -> None:
    """Test that the CMA-ES rejects more than one ``phi`` value."""
    with open(PATH / 'armc_ref.yaml', 'r') as f:
        inp = yaml.load(f.read(), Loader=UniqueLoader)
    inp['monte_carlo'].update(type='FOX.armc.CMAES', path=str(tmp_path))
    inp['phi'] = {'phi': [1, 2]}
    with pytest.raises(ValueError):
        dict_to_armc(inp)


def test_cmaes_popsize_default(tmp_path: Path) -> None:
    """Test the default number of candidates: 4 + 3 ln(n) for n variable parameters."""
    with open(PATH / 'armc_ref.yaml', 'r') as f:
        inp = yaml.load(f.read(), Loader=UniqueLoader)
    inp['monte_carlo'].update(type='FOX.armc.CMAES', path=str(tmp_path))
    armc, _ = dict_to_armc(inp)
    assert isinstance(armc, CMAES)
    n = len(armc._variable_index())
    assertion.eq(n, 14)
    assertion.eq(armc.n_candidates, 4 + int(3 * np.log(n)))


def _without_floats(obj: Any) -> Any:
    """Replace all floats in the nested dictionaries and lists of **obj** with ``0.0``."""
    if isinstance(obj, dict):
        return {k: _without_floats(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_without_floats(v) for v in obj]
    return 0.0 if isinstance(obj, float) else obj


def test_cmaes_yaml(tmp_path: Path) -> None:
    """Test that :meth:`CMAES.to_yaml_dict` gives the same input before and after a run.

    Only the parameter values differ: they are those of the latest first candidate, as
    :class:`ARMC` gives its latest parameters.

    """
    armc, job_kwargs = _get_cmaes(tmp_path, 'run', sigma=0.05)
    hook, armc.package_manager.hook = armc.package_manager.hook, None
    dct1 = armc.to_yaml_dict()
    assertion.eq(dct1['monte_carlo']['popsize'], 3)
    assertion.eq(dct1['monte_carlo']['sigma'], 0.05)

    armc.package_manager.hook = hook
    run_armc(armc, restart=False, **job_kwargs)
    armc.package_manager.hook = None
    dct2 = armc.to_yaml_dict()
    assertion.eq(yaml.dump(_without_floats(dct1)), yaml.dump(_without_floats(dct2)))
    assertion.eq(yaml.dump({**dct1, 'param': None}), yaml.dump({**dct2, 'param': None}))

    # And the output can be read again
    armc2, _ = dict_to_armc(dct2)
    assert isinstance(armc2, CMAES)
    assertion.eq((armc2.popsize, armc2.sigma), (3, 0.05))


def test_cmaes_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Test :func:`FOX.entry_points.main_armc_report` with the .hdf5 file of a CMA-ES run."""
    armc, job_kwargs = _get_cmaes(tmp_path, 'run')
    run_armc(armc, restart=False, **job_kwargs)
    hdf5 = tmp_path / 'run' / 'armc.hdf5'

    with h5py.File(hdf5, 'r') as f:
        param = f['param'][:].reshape(-1, 3, f['param'].shape[-1])
        error = f['aux_error'][:].reshape(-1, 3)
    j, i = np.unravel_index(np.argmin(error), error.shape)

    main_armc_report([str(hdf5), '-o', str(tmp_path / 'report'), '--no-plots'])
    out = capsys.readouterr().out
    assertion.contains(out, f"Lowest error: {error[j, i]:.6g} "
                            f"(super-iteration {j // 2}, sub-iteration {j % 2}, "
                            f"parameter set {i})")
    best = pd.read_csv(tmp_path / 'report' / 'best_param.csv', index_col=[0, 1, 2]).squeeze()
    np.testing.assert_allclose(best.values, param[j, i])
    np.testing.assert_allclose(get_best(hdf5, 'param', i=int(i)).values, param[j, i])

    # The internal state of the CMA-ES is left out when reading all datasets
    dct = from_hdf5(hdf5)
    assertion.assert_(next, (k for k in dct if k.startswith('cmaes')), exception=StopIteration)
    assertion.contains(dct, 'rdf.0')


def test_cmaes_crash(tmp_path: Path) -> None:
    """Test that a crashed MD job only discards its own candidate, not its whole generation."""
    armc, job_kwargs = _get_cmaes(tmp_path, 'run')
    armc.package_manager.hook = _crash(armc.package_manager.hook, {0: [1], 3: [0, 2]})
    run_armc(armc, restart=False, **job_kwargs)
    assertion.assert_(next, armc.package_manager.hook, exception=StopIteration)

    with h5py.File(tmp_path / 'run' / 'armc.hdf5', 'r') as f:
        aux_error = f['aux_error'][:].reshape(-1, 3)
        acceptance = f['acceptance'][:].reshape(-1, 3)
        initial_error = f.attrs['initial_error']

    crashed = np.zeros(aux_error.shape, dtype=bool)
    crashed[0, 1] = crashed[3, 0] = crashed[3, 2] = True
    np.testing.assert_array_equal(np.isposinf(aux_error), crashed)
    np.testing.assert_array_equal(np.isfinite(aux_error), ~crashed)

    # Every generation updated the distribution with its best candidate that did not crash
    assertion.eq(armc._es.countiter, 6)
    np.testing.assert_array_equal(acceptance.sum(axis=1), 1)
    np.testing.assert_array_equal(acceptance.argmax(axis=1), aux_error.argmin(axis=1))
    assertion.assert_(np.any, acceptance & crashed, invert=True)

    # The first candidate holds the initial parameters
    assertion.isclose(initial_error, aux_error[0, 0])
    log = (tmp_path / 'run' / 'armc.log').read_text()
    assertion.contains(log, "1 of 3 MD jobs crashed")
    assertion.contains(log, "2 of 3 MD jobs crashed")
    assertion.contains(log, "all MD jobs crashed", invert=True)


def test_cmaes_crash_all(tmp_path: Path) -> None:
    """Test a first generation in which all MD jobs crashed, initial parameters included."""
    armc, job_kwargs = _get_cmaes(tmp_path, 'run')
    armc.package_manager.hook = _crash(armc.package_manager.hook, {0: [0, 1, 2]})
    run_armc(armc, restart=False, **job_kwargs)

    with h5py.File(tmp_path / 'run' / 'armc.hdf5', 'r') as f:
        aux_error = f['aux_error'][:].reshape(-1, 3)
        acceptance = f['acceptance'][:].reshape(-1, 3)
        initial_error = f.attrs['initial_error']

    # The generation is skipped; the error of the initial parameters stays unknown,
    # rather than being taken from a candidate of a later generation
    assertion.assert_(np.all, np.isposinf(aux_error[0]))
    assertion.assert_(np.all, np.isfinite(aux_error[1:]))
    assertion.assert_(np.any, acceptance[0], invert=True)
    assertion.eq(armc._es.countiter, 5)
    assertion.eq(initial_error, np.inf)
    assertion.contains((tmp_path / 'run' / 'armc.log').read_text(), "all MD jobs crashed")


def test_cmaes_multi_mol(tmp_path: Path) -> None:
    """Test a state-averaged CMA-ES run with two molecules."""
    armc, job_kwargs = _get_cmaes_multi(tmp_path, 'run')
    run_armc(armc, restart=False, **job_kwargs)
    assertion.assert_(next, armc.package_manager.hook, exception=StopIteration)
    assertion.eq(armc.n_candidates, 3)

    # The same run with molecule 0 only
    armc1, job_kwargs1 = _get_cmaes_multi(tmp_path, 'single', n_mol=1)
    run_armc(armc1, restart=False, **job_kwargs1)

    with h5py.File(tmp_path / 'run' / 'armc.hdf5', 'r') as f, \
            h5py.File(tmp_path / 'single' / 'armc.hdf5', 'r') as f1:
        aux_error = f['aux_error'][:]
        acceptance = f['acceptance'][:].reshape(-1, 3)
        index = [k.decode() for k in f['aux_error'].attrs['index']]
        assertion.eq(f['validation/aux_error'].size, 2 * f1['validation/aux_error'].size)
        np.testing.assert_array_equal(f['param'][:], f1['param'][:])
        np.testing.assert_array_equal(aux_error[:, :, :1], f1['aux_error'][:])
        initial_error = f.attrs['initial_error']
    with h5py.File(tmp_path / 'run' / 'armc.xyz.hdf5', 'r') as f:
        assertion.eq(len(f.keys()), 6)

    # One row per PES descriptor and molecule, one column per candidate; descriptor
    # `f"rdf.{m * 3 + c}"` belongs to molecule `m` and candidate `c`.
    # Molecule 1 has twice the PES weight of molecule 0, and the same MD results,
    # so the pairing of PES descriptors, molecules and MD jobs shows in its errors.
    assertion.eq(aux_error.shape, (2, 2, 2, 3))
    assertion.eq(index, [f'rdf.{i}' for i in range(6)])
    np.testing.assert_allclose(aux_error[:, :, 1], 2 * aux_error[:, :, 0], rtol=1e-12)

    # Every candidate is ranked by its error summed over both molecules;
    # as the sum is 3 times the error of molecule 0, the candidates are the same as above
    error = aux_error.sum(axis=2).reshape(-1, 3)
    np.testing.assert_array_equal(acceptance.argmax(axis=1), error.argmin(axis=1))
    assertion.isclose(initial_error, error[0, 0])

    # The MD jobs are ordered by molecule, then candidate,
    # each with the parameters of its candidate and the .psf file of its molecule
    jobs = armc.package_manager['md']
    assertion.eq(len(jobs), 6)
    for i, job in enumerate(jobs):
        lj = job['settings']['lennard_jones']
        param = armc.param.param[i % 3]['lennard_jones']
        for (prm, atoms), value in param.items():
            assertion.isclose(lj.at[prm, atoms], value)
        assertion.eq(Path(job['settings']['psf']).name, f'mol.{i // 3}.psf')


def test_cmaes_multi_mol_restart(tmp_path: Path) -> None:
    """Test that a restarted state-averaged CMA-ES run equals an uninterrupted one."""
    armc1, job_kwargs1 = _get_cmaes_multi(tmp_path, 'ref')
    run_armc(armc1, restart=False, **job_kwargs1)

    armc2, job_kwargs2 = _get_cmaes_multi(tmp_path, 'restart')
    armc2.package_manager.hook = _interrupt_after(armc2.package_manager.hook, 3)
    with pytest.raises(_Interrupt):
        run_armc(armc2, restart=False, **job_kwargs2)

    armc3, job_kwargs3 = _get_cmaes_multi(tmp_path, 'restart', seed=2)
    armc3.package_manager.hook = iter([2 * r for r in load_results(ARMCPT_REF, n=3)[4:5]])
    run_armc(armc3, restart=True, **job_kwargs3)
    assertion.assert_(next, armc3.package_manager.hook, exception=StopIteration)

    with h5py.File(tmp_path / 'ref' / 'armc.hdf5', 'r') as f1, \
            h5py.File(tmp_path / 'restart' / 'armc.hdf5', 'r') as f2:
        for key in ('param', 'acceptance', 'phi', 'aux_error', 'validation/aux_error'):
            np.testing.assert_array_equal(f1[key][:], f2[key][:], err_msg=key)
        assertion.eq(f1.attrs['initial_error'], f2.attrs['initial_error'])


def test_cmaes_multi_mol_yaml(tmp_path: Path) -> None:
    """Test :meth:`CMAES.to_yaml_dict` of a state-averaged run: one job and PES per molecule."""
    armc, job_kwargs = _get_cmaes_multi(tmp_path, 'run')
    hook, armc.package_manager.hook = armc.package_manager.hook, None
    dct1 = armc.to_yaml_dict()

    armc.package_manager.hook = hook
    run_armc(armc, restart=False, **job_kwargs)
    armc.package_manager.hook = None
    dct2 = armc.to_yaml_dict()
    assertion.eq(yaml.dump(_without_floats(dct1)), yaml.dump(_without_floats(dct2)))
    assertion.eq(len(dct2['job']['molecule']), 2)
    assertion.eq(len(dct2['job']['md']['settings']), 2)
    assertion.eq(dct2['pes']['rdf']['weight'], [1.0, 2.0])

    armc2, _ = dict_to_armc(dct2)
    assert isinstance(armc2, CMAES)
    assertion.eq(len(armc2.molecule), 2)


def test_cmaes_multi_mol_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Test :func:`FOX.entry_points.main_armc_report` with a state-averaged CMA-ES run."""
    armc, job_kwargs = _get_cmaes_multi(tmp_path, 'run')
    run_armc(armc, restart=False, **job_kwargs)
    hdf5 = tmp_path / 'run' / 'armc.hdf5'

    with h5py.File(hdf5, 'r') as f:
        param = f['param'][:].reshape(-1, 3, f['param'].shape[-1])
        error = f['aux_error'][:].sum(axis=2).reshape(-1, 3)
    j, i = np.unravel_index(np.argmin(error), error.shape)

    main_armc_report([str(hdf5), '-o', str(tmp_path / 'report'), '--no-plots'])
    out = capsys.readouterr().out
    assertion.contains(out, f"Lowest error: {error[j, i]:.6g} "
                            f"(super-iteration {j // 2}, sub-iteration {j % 2}, "
                            f"parameter set {i})")
    best = pd.read_csv(tmp_path / 'report' / 'best_param.csv', index_col=[0, 1, 2]).squeeze()
    np.testing.assert_allclose(best.values, param[j, i])

    # The RDF of molecule 1 of the best candidate
    rdf = get_best(hdf5, 'rdf', i=3 + int(i))
    rdf_ref = from_hdf5(hdf5, f'rdf.{3 + int(i)}')
    np.testing.assert_allclose(rdf.values, rdf_ref[int(j)].values)


def test_cmaes_multi_mol_charge_raise(tmp_path: Path) -> None:
    """Test that a state-averaged CMA-ES fit rejects variable charges."""
    with open(PATH / 'armc_ref.yaml', 'r') as f:
        dct = yaml.load(f.read(), Loader=UniqueLoader)
    dct['job']['molecule'] = 2 * [dct['job']['molecule']]
    dct['psf']['str_file'] = 2 * [dct['psf']['str_file']]
    del dct['param']['charge']['constraints'][0]  # `$LIGAND` needs a single .psf file
    dct['monte_carlo'].update(type='FOX.armc.CMAES', popsize=3, path=str(tmp_path))
    armc, job_kwargs = dict_to_armc(dct)
    with pytest.raises(NotImplementedError, match='variable charges'):
        run_armc(armc, restart=False, **job_kwargs)


def test_atoms_from_psf() -> None:
    """Test that a single .psf file sets the atom aliases of every molecule."""
    mol = MultiMolecule(np.zeros((1, 2, 3)), atoms={'C': [0], 'O': [1]})
    atom_dict = {'CG2O3': ('C', np.array([0]))}
    mol_list = [mol.copy(), None, mol.copy()]
    AtomsFromPSF(atom_dict)(mol_list)
    for m in (mol_list[0], mol_list[2]):
        assert m is not None
        assertion.eq(list(m.atoms_alias), ['CG2O3'])

    # With one .psf file per molecule, every molecule gets its own
    atom_dict2 = {'OG2D2': ('O', np.array([0]))}
    mol_list2 = [mol.copy(), mol.copy()]
    AtomsFromPSF(atom_dict, atom_dict2)(mol_list2)
    assertion.eq([list(m.atoms_alias) for m in mol_list2], [['CG2O3'], ['OG2D2']])

    # With several copies of every molecule (a state-averaged CMA-ES fit),
    # ordered by molecule, every copy gets the .psf file of its molecule
    mol_list3 = [mol.copy(), None, mol.copy(), mol.copy(), mol.copy(), None]
    AtomsFromPSF(atom_dict, atom_dict2)(mol_list3)
    aliases = [None if m is None else list(m.atoms_alias) for m in mol_list3]
    assertion.eq(aliases, [['CG2O3'], None, ['CG2O3'], ['OG2D2'], ['OG2D2'], None])
