from pathlib import Path
import os
import pytest

from dptb_pilot.tools.executor import NestedPathDispatcherExecutor


def test_bohrium_generated_scripts_use_linux_newlines(monkeypatch, tmp_path):
    from dpdispatcher.contexts.dp_cloud_server_context import BohriumContext
    from dpdispatcher.machines.dp_cloud_server import Bohrium
    from dpdispatcher.submission import Job, Resources, Task
    from dptb_pilot.tools.executor import register_nested_path_dispatcher

    # Exercise the actual generator without logging in or uploading a job.
    monkeypatch.setattr(BohriumContext, 'write_local_file', BohriumContext.write_local_file)
    register_nested_path_dispatcher()
    writer = BohriumContext.write_local_file
    register_nested_path_dispatcher()
    assert BohriumContext.write_local_file is writer
    context = BohriumContext.__new__(BohriumContext)
    context.local_root = str(tmp_path)
    context.remote_root = '/home/test'
    machine = Bohrium.__new__(Bohrium)
    machine.context = context
    resources = Resources.load_from_dict({'group_size': 1})
    task = Task.load_from_dict({'command': 'python3 script.py', 'task_work_path': './'})
    job = Job([task], resources=resources, machine=machine)
    filename = machine.gen_local_script(job)
    for name in (filename, filename + '.run'):
        content = (tmp_path / name).read_bytes()
        assert b'\n' in content
        assert b'\r' not in content
    assert b'python3 script.py' in (tmp_path / (filename + '.run')).read_bytes()
    result = context.write_local_file('mixed.sub', 'a\r\nb\rc\n')
    assert result == str(tmp_path / 'mixed.sub')
    assert Path(result).read_bytes() == b'a\nb\nc\n'


@pytest.mark.skipif(os.name != 'nt', reason='Windows junction staging')
def test_package_staging_without_symlink_privilege(monkeypatch, tmp_path):
    from dptb_pilot.tools.executor import _PortableDispatcherOS
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'module.py').write_text('value = 1')
    target = tmp_path / 'staged'

    def denied(*args, **kwargs):
        error = OSError('no symlink privilege')
        error.winerror = 1314
        raise error

    monkeypatch.setattr(os, 'symlink', denied)
    adapter = _PortableDispatcherOS()
    try:
        adapter.symlink(str(source), str(target))
        adapter.symlink(str(source), str(target))
        assert (target / 'module.py').read_text() == 'value = 1'
        assert os.path.samefile(source, target)
    finally:
        if target.exists():
            os.rmdir(target)
    assert (source / 'module.py').exists()


def test_nested_paths_are_added_to_forward_files(monkeypatch, tmp_path):
    pp = tmp_path / 'C.upf'
    orb = tmp_path / 'C.orb'
    pp.write_text('pp')
    orb.write_text('orb')
    captured = {}

    def fake_submit(self, fn, kwargs):
        captured['kwargs'] = kwargs
        captured['packages'] = list(self.python_packages)
        return {'job_id': 'test'}

    monkeypatch.setattr(
        'dp.agent.server.executor.dispatcher_executor.DispatcherExecutor.submit',
        fake_submit,
    )
    executor = NestedPathDispatcherExecutor(
        machine={'context_type': 'SSHContext'},
    )

    result = executor.submit(
        lambda **kwargs: kwargs,
        {'pp_orb_paths': [pp, orb], 'stru_path': tmp_path / 'STRU'},
    )

    assert result == {'job_id': 'test'}
    forwarded_paths = captured['kwargs']['pp_orb_paths']
    assert [path.name for path in forwarded_paths] == ['C.upf', 'C.orb']
    assert captured['kwargs']['stru_path'] == tmp_path / 'STRU'
    assert len(set(path.parts[0] for path in forwarded_paths)) == 1
    assert any('.dptb_nested_inputs_' in package for package in captured['packages'])
    assert all('.dptb_nested_inputs_' not in package for package in executor.python_packages)


def test_nested_paths_preserve_conflicting_basenames(monkeypatch, tmp_path):
    first = tmp_path / 'a' / 'same.upf'
    second = tmp_path / 'b' / 'same.upf'
    first.parent.mkdir()
    second.parent.mkdir()
    first.write_text('first')
    second.write_text('second')
    captured = {}

    def fake_submit(self, fn, kwargs):
        captured['kwargs'] = kwargs
        return {'job_id': 'test'}

    monkeypatch.setattr(
        'dp.agent.server.executor.dispatcher_executor.DispatcherExecutor.submit',
        fake_submit,
    )
    executor = NestedPathDispatcherExecutor(machine={'context_type': 'SSHContext'})

    executor.submit(lambda **kwargs: kwargs, {'paths': [first, second, first]})

    forwarded = captured['kwargs']['paths']
    assert forwarded[0].name == forwarded[1].name == 'same.upf'
    assert forwarded[0].parent != forwarded[1].parent
    assert forwarded[2] == forwarded[0]


def test_missing_remote_result_is_not_reported_as_empty_success(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        'dp.agent.server.executor.dispatcher_executor.DispatcherExecutor.get_results',
        lambda self, job_id: {},
    )
    executor = NestedPathDispatcherExecutor(machine={'context_type': 'SSHContext'})

    try:
        executor.get_results('job-123')
    except RuntimeError as exc:
        assert 'job-123' in str(exc)
        assert 'results.txt' in str(exc)
    else:
        raise AssertionError('Missing remote results should raise an error')
