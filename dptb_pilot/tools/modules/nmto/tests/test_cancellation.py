"""Portable contract checks; real POSIX process groups need Linux acceptance."""
from types import SimpleNamespace
from unittest.mock import Mock
import subprocess

import pytest

from dptb_pilot.tools.modules.nmto import common


def posix_signals(monkeypatch):
    handlers = {15: 'term', 2: 'int', 1: 'hup'}
    calls = []
    monkeypatch.setattr(common, 'os', SimpleNamespace(name='posix', killpg=lambda *args: calls.append(args)))
    monkeypatch.setattr(common, 'signal', SimpleNamespace(
        SIGTERM=15, SIGINT=2, SIGHUP=1, SIGKILL=9,
        getsignal=lambda sig: handlers[sig],
        signal=lambda sig, handler: handlers.__setitem__(sig, handler)))
    return handlers, calls


@pytest.mark.parametrize('signum', [15, 2, 1])
def test_cancel_forwards_and_restores_handlers(monkeypatch, signum):
    handlers, calls = posix_signals(monkeypatch)
    process = Mock(pid=4321)
    process.poll.return_value = -signum
    with pytest.raises(SystemExit) as error:
        with common._forward_cancellation(process):
            handlers[signum](signum, None)
    assert error.value.code == 128 + signum
    assert calls == [(4321, signum), (4321, 9)]
    assert handlers == {15: 'term', 2: 'int', 1: 'hup'}
    process.wait.assert_any_call(timeout=5)


def test_timeout_kills_tree_without_grace_period(monkeypatch):
    handlers, calls = posix_signals(monkeypatch)
    process = Mock(pid=4321)
    process.poll.return_value = None
    with pytest.raises(subprocess.TimeoutExpired):
        with common._forward_cancellation(process):
            raise subprocess.TimeoutExpired('native', 1)
    assert calls == [(4321, 9)]
    process.kill.assert_called_once()
    process.wait.assert_called_once_with()
    assert handlers == {15: 'term', 2: 'int', 1: 'hup'}


def test_stubborn_cancelled_process_is_reaped(monkeypatch):
    handlers, calls = posix_signals(monkeypatch)
    process = Mock(pid=4321)
    process.wait.side_effect = [subprocess.TimeoutExpired('native', 5), 0]
    process.poll.return_value = None
    with pytest.raises(SystemExit):
        with common._forward_cancellation(process):
            handlers[15](15, None)
    assert calls == [(4321, 15), (4321, 9)]
    process.kill.assert_called_once()
