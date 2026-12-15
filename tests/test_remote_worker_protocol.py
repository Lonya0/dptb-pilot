import asyncio
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / 'full_codex_plugin' / 'dptb-pilot-full'))
from runtime import remote_worker
from runtime.executors.remote import RemoteExecutor, RemoteOperationError, RemoteSubmissionUncertain


@pytest.mark.parametrize('error,uncertain', [(ValueError('bad input'), False), (RemoteSubmissionUncertain('lost response'), True)])
def test_worker_reports_original_failure(monkeypatch, capsys, error, uncertain):
    def fail():
        raise error
    monkeypatch.setattr(remote_worker, 'dispatch', fail)
    assert remote_worker.main() == 1
    response = json.loads(capsys.readouterr().out)
    assert response['uncertain'] is uncertain
    assert str(error) in response['error']


def test_worker_keeps_library_prints_out_of_json(monkeypatch, capsys):
    def dispatch():
        print('library diagnostic')
        return {'job_id': '123'}
    monkeypatch.setattr(remote_worker, 'dispatch', dispatch)
    assert remote_worker.main() == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)['data']['job_id'] == '123'
    assert 'library diagnostic' in captured.err


def test_empty_submit_response_is_uncertain_and_retains_stderr(monkeypatch, tmp_path):
    class Child:
        returncode = 1
        async def communicate(self, data):
            return b'', b'original child failure'
    async def spawn(*args, **kwargs):
        assert kwargs['env']['PYTHONSAFEPATH'] == '1'
        return Child()
    monkeypatch.setattr(asyncio, 'create_subprocess_exec', spawn)
    monkeypatch.setenv('DPTB_PILOT_WORKSPACE', str(tmp_path))
    with pytest.raises(RemoteOperationError, match='original child failure') as raised:
        asyncio.run(RemoteExecutor()._isolated_call({'operation': 'submit'}, tmp_path))
    assert raised.value.uncertain


def test_remote_paths_are_staged_and_commands_remain_strings(tmp_path):
    import jsonpickle
    from types import SimpleNamespace

    def tool(workflow_workspace_path: Path, command: str):
        pass

    class Registry:
        def get(self, name):
            return SimpleNamespace(function=tool)

    source = tmp_path / 'project'
    source.mkdir()
    (source / 'input.json').write_text('{}')
    run = tmp_path / 'run'
    run.mkdir()
    result = RemoteExecutor(Registry())._stage_args('test', {}, 'tool', {
        'workflow_workspace_path': str(source), 'command': '/opt/env/bin/dp'
    }, run)
    assert result['command'] == '/opt/env/bin/dp'
    staged = result['workflow_workspace_path']
    assert not staged.is_absolute()
    assert (run / staged / 'input.json').is_file()
    encoded = jsonpickle.dumps(staged)
    assert 'WindowsPath' not in encoded
    assert 'pathlib.Path' in encoded
    assert isinstance(jsonpickle.loads(encoded), Path)
